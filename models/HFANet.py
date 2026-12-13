"""HFANet: Hierarchical Feature Adaptation Network for multi-exposure HDR reconstruction."""

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "HFANet",
    "HierarchicalFeatureAdaptationModule",
    "ResidualLocalGlobalAttentionGroup",
    "LocalGlobalAttentionBlock",
]


class DropPath(nn.Module):
    """Stochastic depth per sample along residual branches."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


def window_partition(x, window_size):
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return windows.view(-1, window_size, window_size, c)


def window_reverse(windows, window_size, h, w, batch_size):
    b = batch_size
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(b, h, w, -1)


class LayerNorm2D(nn.Module):
    """Channel-wise LayerNorm over 2D feature maps (B, C, H, W)."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()

    def flops(self, h, w):
        return 2 * h * w * self.dim


class DepthwiseConvToken(nn.Module):
    """Depthwise spatial convolution operating on flattened token sequences."""

    def __init__(self, hidden_features, kernel_size=5):
        super().__init__()
        self.hidden_features = hidden_features
        self.kernel_size = kernel_size
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(
                hidden_features,
                hidden_features,
                kernel_size=kernel_size,
                stride=1,
                padding=(kernel_size - 1) // 2,
                groups=hidden_features,
            ),
            nn.GELU(),
        )

    def forward(self, x, x_size):
        h, w = x_size
        b, n, c = x.shape
        if h * w != n:
            raise ValueError(f"Expected {h}x{w}={h * w} tokens, got {n}")
        x = x.transpose(1, 2).reshape(b, c, h, w)
        x = self.depthwise_conv(x)
        return x.flatten(2).transpose(1, 2).contiguous()

    def flops(self, h, w):
        return h * w * self.hidden_features * self.kernel_size * self.kernel_size


class ConvFFN(nn.Module):
    """Convolutional feed-forward network with residual depthwise mixing."""

    def __init__(self, in_features, hidden_features=None, out_features=None, kernel_size=5):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.dwconv = DepthwiseConvToken(hidden_features, kernel_size)
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x, x_size):
        x = self.fc1(x)
        x = self.act(x)
        x = x + self.dwconv(x, x_size)
        return self.fc2(x)

    def flops(self, h, w):
        flops = h * w * self.in_features * self.hidden_features
        flops += self.dwconv.flops(h, w)
        flops += h * w * self.hidden_features * self.out_features
        return flops


class LocalWindowMHSA(nn.Module):
    """Multi-head self-attention within shifted local windows (Local W-MHSA)."""

    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.fast_fp16 = False
        self.attention_chunk_size = 32768
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )

        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        self.proj = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def _forward_fast_fp16(self, qkv, mask=None):
        b_windows, tokens, channels3 = qkv.shape
        channels = channels3 // 3
        qkv = qkv.reshape(
            b_windows,
            tokens,
            3,
            self.num_heads,
            channels // self.num_heads,
        )
        qkv = qkv.permute(2, 0, 3, 1, 4).contiguous()
        query, key, value = qkv[0], qkv[1], qkv[2]

        bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ]
        bias = bias.view(tokens, tokens, -1).permute(2, 0, 1)
        bias = bias.contiguous().unsqueeze(0).to(dtype=query.dtype)

        chunk_size = max(int(self.attention_chunk_size), 1)
        num_windows = mask.shape[0] if mask is not None else 0
        fp16_mask = (
            mask
            if mask is None or mask.dtype == query.dtype
            else mask.to(dtype=query.dtype)
        )
        outputs = []
        for start in range(0, b_windows, chunk_size):
            end = min(start + chunk_size, b_windows)
            if fp16_mask is None:
                attention_mask = bias
            elif b_windows == num_windows:
                attention_mask = bias + fp16_mask[start:end].unsqueeze(1)
            else:
                window_indices = torch.arange(
                    start, end, device=query.device
                ).remainder(num_windows)
                attention_mask = (
                    bias + fp16_mask.index_select(0, window_indices).unsqueeze(1)
                )
            outputs.append(
                F.scaled_dot_product_attention(
                    query[start:end],
                    key[start:end],
                    value[start:end],
                    attn_mask=attention_mask,
                )
            )

        x = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        x = x.transpose(1, 2).reshape(b_windows, tokens, channels)
        return self.proj(x)

    def forward(self, qkv, mask=None):
        if self.fast_fp16 and not self.training and qkv.dtype == torch.float16:
            return self._forward_fast_fp16(qkv, mask)

        input_dtype = qkv.dtype
        device_type = qkv.device.type

        with torch.autocast(device_type=device_type, enabled=False):
            qkv = qkv.float()
            b_, n, c3 = qkv.shape
            c = c3 // 3
            qkv = qkv.reshape(b_, n, 3, self.num_heads, c // self.num_heads)
            qkv = qkv.permute(2, 0, 3, 1, 4).contiguous()
            q, k, v = qkv[0], qkv[1], qkv[2]

            bias = self.relative_position_bias_table[
                self.relative_position_index.view(-1)
            ]
            bias = bias.view(
                self.window_size * self.window_size,
                self.window_size * self.window_size,
                -1,
            )
            bias = bias.permute(2, 0, 1).contiguous().unsqueeze(0)

            if mask is not None:
                num_windows = mask.shape[0]
                batch = b_ // num_windows
                attn_mask = bias.unsqueeze(1) + mask.float().unsqueeze(1).unsqueeze(0)
                attn_mask = attn_mask.expand(batch, -1, -1, -1, -1)
                attn_mask = attn_mask.reshape(b_, self.num_heads, n, n)
            else:
                attn_mask = bias

            x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            x = x.transpose(1, 2).reshape(b_, n, c)
            x = self.proj(x)

        return x.to(dtype=input_dtype)

    def flops(self, h, w):
        tokens = self.window_size * self.window_size
        num_windows = (h // self.window_size) * (w // self.window_size)
        head_dim = self.dim // self.num_heads
        flops = num_windows * self.num_heads * tokens * head_dim * tokens
        flops += num_windows * self.num_heads * tokens * tokens * head_dim
        flops += h * w * self.dim * self.dim
        return flops


class GlobalLinearMHSA(nn.Module):
    """Global linear multi-head self-attention with ELU+1 kernel and 3x3 depthwise LePE."""

    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.fast_fp16 = False
        self.qk = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.elu = nn.ELU()
        self.lepe = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def _forward_fast_fp16(self, x, x_size):
        batch, tokens, channels = x.shape
        height, width = x_size
        if height * width != tokens:
            raise ValueError(
                f"Expected {height}x{width}={height * width} tokens, got {tokens}"
            )

        head_dim = channels // self.num_heads
        qk = self.qk(x).reshape(
            batch, tokens, 2, self.num_heads, head_dim
        )
        qk = qk.permute(2, 0, 3, 1, 4).contiguous()
        query, key = qk[0], qk[1]
        value = x.reshape(batch, tokens, self.num_heads, head_dim)
        value = value.permute(0, 2, 1, 3).contiguous()

        query = self.elu(query) + 1.0
        key = self.elu(key) + 1.0
        denominator = query @ key.mean(dim=-2, keepdim=True).transpose(-2, -1)
        normalizer = (denominator + 1e-6).reciprocal()
        scale = tokens ** -0.5
        key_value = (key.transpose(-2, -1) * scale) @ (value * scale)
        output = query @ key_value * normalizer
        output = output.transpose(1, 2).reshape(batch, tokens, channels)

        value_2d = value.transpose(1, 2).reshape(
            batch, height, width, channels
        )
        value_2d = value_2d.permute(0, 3, 1, 2).contiguous()
        lepe = self.lepe(value_2d).flatten(2).transpose(1, 2)
        return output + lepe

    def forward(self, x, x_size):
        if self.fast_fp16 and not self.training and x.dtype == torch.float16:
            return self._forward_fast_fp16(x, x_size)

        input_dtype = x.dtype
        device_type = x.device.type

        with torch.autocast(device_type=device_type, enabled=False):
            x = x.float()
            b, n, c = x.shape
            h, w = x_size
            if h * w != n:
                raise ValueError(f"Expected {h}x{w}={h * w} tokens, got {n}")

            head_dim = c // self.num_heads
            qk = self.qk(x).reshape(b, n, 2, self.num_heads, head_dim)
            qk = qk.permute(2, 0, 3, 1, 4).contiguous()
            q, k = qk[0], qk[1]
            v = x.reshape(b, n, self.num_heads, head_dim)
            v = v.permute(0, 2, 1, 3).contiguous()

            # Positive feature map phi(z) = ELU(z) + 1 and O(P) KV aggregation.
            q = self.elu(q) + 1.0
            k = self.elu(k) + 1.0
            denominator = q @ k.mean(dim=-2, keepdim=True).transpose(-2, -1)
            z = (denominator + 1e-6).reciprocal()
            scale = n ** -0.5
            kv = (k.transpose(-2, -1) * scale) @ (v * scale)
            out = q @ kv * z
            out = out.transpose(1, 2).reshape(b, n, c)

            v_2d = v.transpose(1, 2).reshape(b, h, w, c)
            v_2d = v_2d.permute(0, 3, 1, 2).contiguous()
            lepe = self.lepe(v_2d).flatten(2).transpose(1, 2)
            out = out + lepe

        return out.to(dtype=input_dtype)

    def flops(self, h, w):
        tokens = h * w
        head_dim = self.dim // self.num_heads
        flops = tokens * self.dim * (2 * self.dim)
        flops += 2 * tokens * self.num_heads * head_dim * head_dim
        flops += tokens * self.dim * 9
        return flops


class GlobalLinearMHSAMixer(nn.Module):
    """Input projection, 3x3 depthwise convolution, Global Linear MHSA, and output projection."""

    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.in_proj = nn.Linear(dim, dim)
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.act = nn.SiLU()
        self.attn = GlobalLinearMHSA(dim, num_heads, qkv_bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, x_size):
        b, n, c = x.shape
        h, w = x_size
        if h * w != n:
            raise ValueError(f"Expected {h}x{w}={h * w} tokens, got {n}")
        x = self.in_proj(x)
        x = x.transpose(1, 2).reshape(b, c, h, w)
        x = self.act(self.dwconv(x))
        x = x.flatten(2).transpose(1, 2).contiguous()
        x = self.attn(x, x_size)
        return self.out_proj(x)

    def flops(self, h, w):
        tokens = h * w
        flops = tokens * self.dim * self.dim
        flops += tokens * self.dim * 9
        flops += self.attn.flops(h, w)
        flops += tokens * self.dim * self.dim
        return flops


def build_gaussian_kernel(kernel_size, sigma):
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    if kernel_size == 1:
        return torch.ones(1, 1, 1, 1, dtype=torch.float32)

    half = kernel_size // 2
    coords = torch.arange(-half, half + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, kernel_size, kernel_size)


def stable_softmax(logits, dim):
    return torch.softmax(logits.float(), dim=dim).to(dtype=logits.dtype)


class LDRBrightnessExtractor(nn.Module):
    """Extract a smoothed low-frequency brightness map from nonlinear LDR channels."""

    def __init__(self, kernel_size=15, sigma=2.5):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.register_buffer("kernel", build_gaussian_kernel(self.kernel_size, sigma))

    def forward(self, frame):
        brightness = frame[:, 3:6].mean(dim=1, keepdim=True).clamp(0.0, 1.0)
        pad = self.kernel_size // 2
        brightness = F.pad(brightness, (pad, pad, pad, pad), mode="reflect")
        return F.conv2d(brightness, self.kernel.to(dtype=brightness.dtype)).clamp(0.0, 1.0)

    def flops(self, h, w):
        return h * w * self.kernel_size * self.kernel_size


class GlobalContextRouter(nn.Module):
    """Project a global context vector into bounded dictionary-routing biases."""

    def __init__(self, context_dim, hidden_dim, num_embeddings, scale=0.25):
        super().__init__()
        self.context_dim = int(context_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_embeddings = int(num_embeddings)
        self.scale = float(scale)
        self.net = nn.Sequential(
            nn.Linear(self.context_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.num_embeddings),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, context):
        return self.scale * torch.tanh(self.net(context))

    def flops(self):
        return (
            self.context_dim * self.hidden_dim
            + self.hidden_dim * self.num_embeddings
        )


class AdaptiveFeatureDictionary(nn.Module):
    """Frame-specific adaptive dictionary routed by spatial, frame, and bracket cues."""

    def __init__(self, dim, num_embeddings=16, hidden_dim=24,
                 brightness_sigma=0.20, brightness_strength=1.0,
                 content_scale=0.5, context_scale=0.25):
        super().__init__()
        self.dim = int(dim)
        self.num_embeddings = int(num_embeddings)
        self.hidden_dim = int(hidden_dim)
        self.brightness_sigma = float(brightness_sigma)
        self.brightness_strength = float(brightness_strength)
        self.content_scale = float(content_scale)

        self.router = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, num_embeddings, 1, 1, 0),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.frame_router = GlobalContextRouter(
            context_dim=dim,
            hidden_dim=hidden_dim,
            num_embeddings=num_embeddings,
            scale=context_scale,
        )
        self.bracket_router = GlobalContextRouter(
            context_dim=dim,
            hidden_dim=hidden_dim,
            num_embeddings=num_embeddings,
            scale=context_scale,
        )

        dictionary = torch.empty(num_embeddings, dim)
        nn.init.trunc_normal_(dictionary, std=0.02)
        self.dictionary = nn.Parameter(dictionary)
        centers = torch.linspace(0.0, 1.0, steps=num_embeddings, dtype=torch.float32)
        self.register_buffer("brightness_centers", centers.view(1, num_embeddings, 1, 1))

    def forward(self, feature, brightness, frame_context, bracket_context):
        sigma = max(self.brightness_sigma, 1e-6)
        brightness_logits = -(
            (brightness - self.brightness_centers) ** 2
        ) / (2.0 * sigma * sigma)
        brightness_logits = self.brightness_strength * brightness_logits
        content_logits = self.content_scale * torch.tanh(self.router(feature))
        frame_logits = self.frame_router(frame_context).unsqueeze(-1).unsqueeze(-1)
        bracket_logits = self.bracket_router(bracket_context).unsqueeze(-1).unsqueeze(-1)
        weights = stable_softmax(
            brightness_logits + content_logits + frame_logits + bracket_logits,
            dim=1,
        )
        dictionary = self.dictionary.to(dtype=weights.dtype)
        return torch.einsum("bkhw,kc->bchw", weights, dictionary)

    def flops(self, h, w):
        flops = h * w * self.dim * self.hidden_dim
        flops += h * w * self.hidden_dim * 9
        flops += h * w * self.hidden_dim * self.num_embeddings
        flops += h * w * self.num_embeddings * self.dim
        flops += self.frame_router.flops() + self.bracket_router.flops()
        return flops


class FeatureAdaptationFFN(nn.Module):
    """Residual convolutional feed-forward block fusing shallow features and embeddings."""

    def __init__(self, dim, expansion=2, kernel_size=5):
        super().__init__()
        hidden_dim = max(int(dim * expansion), dim)
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.kernel_size = int(kernel_size)
        self.feature_proj = nn.Conv2d(dim, hidden_dim, 1, 1, 0)
        self.embedding_proj = nn.Conv2d(dim, hidden_dim, 1, 1, 0)
        self.act1 = nn.GELU()
        self.dwconv = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size,
            1,
            kernel_size // 2,
            groups=hidden_dim,
        )
        self.act2 = nn.GELU()
        self.proj_out = nn.Conv2d(hidden_dim, dim, 1, 1, 0)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, feature, embedding):
        hidden = self.feature_proj(feature) + self.embedding_proj(embedding)
        hidden = self.act1(hidden)
        hidden = self.dwconv(hidden)
        hidden = self.act2(hidden)
        return self.proj_out(hidden)

    def flops(self, h, w):
        flops = 2 * h * w * self.dim * self.hidden_dim
        flops += h * w * self.hidden_dim * self.kernel_size * self.kernel_size
        flops += h * w * self.hidden_dim * self.dim
        return flops


class HierarchicalFeatureAdaptationModule(nn.Module):
    """Hierarchical Feature Adaptation Module (HFAM) with spatial, frame, and bracket cues."""

    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)
        self.num_frames = 3
        self.brightness_extractor = LDRBrightnessExtractor(kernel_size=15, sigma=2.5)
        self.context_projectors = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
            )
            for _ in range(self.num_frames)
        ])
        self.dictionaries = nn.ModuleList([
            AdaptiveFeatureDictionary(
                dim=dim,
                num_embeddings=16,
                hidden_dim=24,
                brightness_sigma=0.20,
                brightness_strength=1.0,
                content_scale=0.5,
                context_scale=0.25,
            )
            for _ in range(self.num_frames)
        ])
        self.fusion_blocks = nn.ModuleList([
            FeatureAdaptationFFN(dim=dim, expansion=2, kernel_size=5)
            for _ in range(self.num_frames)
        ])

    def forward(self, features, frames):
        frame_states = []
        for feature, projector in zip(features, self.context_projectors):
            pooled = F.adaptive_avg_pool2d(feature, output_size=1).flatten(1)
            frame_states.append(projector(pooled))
        bracket_state = torch.stack(frame_states, dim=0).mean(dim=0)

        outputs = []
        for frame_idx, (feature, frame) in enumerate(zip(features, frames)):
            brightness = self.brightness_extractor(frame)
            frame_deviation = frame_states[frame_idx] - bracket_state
            embedding = self.dictionaries[frame_idx](
                feature,
                brightness,
                frame_deviation,
                bracket_state,
            )
            outputs.append(feature + self.fusion_blocks[frame_idx](feature, embedding))
        return tuple(outputs)

    def flops(self, h, w):
        per_frame_blur = self.brightness_extractor.flops(h, w)
        flops = 3 * per_frame_blur
        flops += 3 * (h * w * self.dim + self.dim * self.dim)
        for dictionary, fusion_block in zip(self.dictionaries, self.fusion_blocks):
            flops += dictionary.flops(h, w) + fusion_block.flops(h, w)
        return flops


class LocalGlobalAttentionBlock(nn.Module):
    """Local-Global Attention (LGA) Block alternating Local W-MHSA and Global Linear MHSA."""

    def __init__(self, dim, num_heads, window_size, shift_size,
                 convffn_kernel_size, mlp_ratio, drop_path=0.0, mask_cache=None):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.mask_dtype = torch.float32

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.wqkv = nn.Linear(dim, 3 * dim, bias=True)
        self.win_mhsa = LocalWindowMHSA(dim, window_size, num_heads)
        self.linear_mixer = GlobalLinearMHSAMixer(dim, num_heads)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.convffn1 = ConvFFN(dim, mlp_hidden_dim, kernel_size=convffn_kernel_size)
        self.convffn2 = ConvFFN(dim, mlp_hidden_dim, kernel_size=convffn_kernel_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self._mask_cache = {} if mask_cache is None else mask_cache

    def get_mask(self, x_size, device):
        if self.shift_size == 0:
            return None
        cache_key = (
            x_size[0],
            x_size[1],
            self.window_size,
            self.shift_size,
            device,
            self.mask_dtype,
        )
        if cache_key in self._mask_cache:
            return self._mask_cache[cache_key]

        h, w = x_size
        img_mask = torch.zeros(
            (1, h, w, 1), device=device, dtype=self.mask_dtype
        )
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        count = 0
        for h_slice in h_slices:
            for w_slice in w_slices:
                img_mask[:, h_slice, w_slice, :] = count
                count += 1

        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
        if not self.training:
            self._mask_cache.clear()
        self._mask_cache[cache_key] = attn_mask
        return attn_mask

    def forward(self, x, x_size):
        h, w = x_size
        b, n, c = x.shape

        norm1_x = self.norm1(x)
        qkv = self.wqkv(norm1_x).reshape(b, h, w, 3 * c)

        if self.shift_size > 0:
            shifted_qkv = torch.roll(qkv, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = self.get_mask(x_size, x.device)
        else:
            shifted_qkv = qkv
            attn_mask = None

        x_windows = window_partition(shifted_qkv, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, 3 * c)
        attn_windows = self.win_mhsa(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        shifted_x = window_reverse(attn_windows, self.window_size, h, w, b)

        if self.shift_size > 0:
            attn_x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_x = shifted_x

        x = x + self.drop_path(attn_x.view(b, n, c))
        x = x + self.drop_path(self.convffn1(self.norm2(x), x_size))
        x = x + self.drop_path(self.linear_mixer(self.norm3(x), x_size))
        x = x + self.drop_path(self.convffn2(self.norm4(x), x_size))
        return x

    def flops(self, h, w):
        tokens = h * w
        flops = tokens * self.dim * (3 * self.dim)
        flops += self.win_mhsa.flops(h, w)
        flops += self.convffn1.flops(h, w)
        flops += self.linear_mixer.flops(h, w)
        flops += self.convffn2.flops(h, w)
        flops += tokens * self.dim * 4
        return flops


class ResidualLocalGlobalAttentionGroup(nn.Module):
    """Residual Local-Global Attention Group (RLAG)."""

    def __init__(self, dim, depth, num_heads, window_size, convffn_kernel_size,
                 mlp_ratio, resi_connection="1conv", dpr=None, mask_cache=None):
        super().__init__()
        self.dim = dim
        dpr = [0.0] * depth if dpr is None else dpr
        self.layers = nn.ModuleList([
            LocalGlobalAttentionBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if i % 2 == 0 else window_size // 2,
                convffn_kernel_size=convffn_kernel_size,
                mlp_ratio=mlp_ratio,
                drop_path=dpr[i],
                mask_cache=mask_cache,
            )
            for i in range(depth)
        ])

        if resi_connection == "1conv":
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == "3conv":
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1),
            )
        else:
            raise ValueError(f"Unsupported resi_connection: {resi_connection}")

    def forward(self, x):
        h, w = x.shape[-2:]
        b, c = x.shape[:2]
        res = x.flatten(2).transpose(1, 2)
        for layer in self.layers:
            res = layer(res, (h, w))
        res = res.transpose(1, 2).reshape(b, c, h, w)
        return self.conv(res) + x

    def flops(self, h, w):
        flops = sum(layer.flops(h, w) for layer in self.layers)
        if isinstance(self.conv, nn.Conv2d):
            flops += h * w * self.dim * self.dim * 9
        else:
            flops += h * w * self.dim * (self.dim // 4) * 9
            flops += h * w * (self.dim // 4) * (self.dim // 4)
            flops += h * w * (self.dim // 4) * self.dim * 9
        return flops


class HFANet(nn.Module):
    """Hierarchical Feature Adaptation Network for multi-exposure HDR reconstruction."""

    def __init__(self, in_chans=6, embed_dim=60, depths=(3, 3, 3, 3),
                 num_heads=4, window_size=8, convffn_kernel_size=5,
                 mlp_ratio=1.6, resi_connection="1conv",
                 drop_path_rate=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.resi_connection = resi_connection
        self._inference_channels_last = False
        if embed_dim % 3 != 0:
            raise ValueError("embed_dim must be divisible by 3.")
        self.split_dim = embed_dim // 3

        self.conv_f1 = nn.Conv2d(in_chans, self.split_dim, 3, 1, 1)
        self.conv_f2 = nn.Conv2d(in_chans, self.split_dim, 3, 1, 1)
        self.conv_f3 = nn.Conv2d(in_chans, self.split_dim, 3, 1, 1)

        self.hfam = HierarchicalFeatureAdaptationModule(self.split_dim)

        self.norm_before_backbone = LayerNorm2D(embed_dim)
        self._shared_mask_cache = {}
        dpr = [value.item() for value in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        dpr_index = 0
        for depth in depths:
            self.layers.append(ResidualLocalGlobalAttentionGroup(
                dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
                window_size=window_size,
                convffn_kernel_size=convffn_kernel_size,
                mlp_ratio=mlp_ratio,
                resi_connection=resi_connection,
                dpr=dpr[dpr_index:dpr_index + depth],
                mask_cache=self._shared_mask_cache,
            ))
            dpr_index += depth

        self.norm = LayerNorm2D(embed_dim)
        if resi_connection == "1conv":
            self.conv_after_body = nn.Conv2d(embed_dim, self.split_dim, 3, 1, 1)
        elif resi_connection == "3conv":
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, self.split_dim, 3, 1, 1),
            )
        else:
            raise ValueError(f"Unsupported resi_connection: {resi_connection}")
        self.conv_last = nn.Conv2d(self.split_dim, 3, 3, 1, 1)

    def forward_features(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)

    def clear_runtime_cache(self):
        for module in self.modules():
            if isinstance(module, LocalGlobalAttentionBlock):
                module._mask_cache.clear()

    def optimize_for_inference(
        self,
        attention_chunk_size=32768,
        channels_last=True,
    ):
        """Convert model to FP16 with chunked local-window attention for fast inference."""
        if attention_chunk_size < 1:
            raise ValueError("attention_chunk_size must be positive.")

        self.eval()
        self.half()
        if channels_last:
            self.to(memory_format=torch.channels_last)
        self._inference_channels_last = bool(channels_last)
        self.clear_runtime_cache()

        for module in self.modules():
            if isinstance(module, LocalWindowMHSA):
                module.fast_fp16 = True
                module.attention_chunk_size = int(attention_chunk_size)
            elif isinstance(module, GlobalLinearMHSA):
                module.fast_fp16 = True
            elif isinstance(module, LocalGlobalAttentionBlock):
                module.mask_dtype = torch.float16
                module._mask_cache = self._shared_mask_cache
        return self

    def prepare_inference_input(self, x, non_blocking=True):
        """Match input tensor device, dtype, and memory format to the model."""
        parameter = next(self.parameters())
        x = x.to(
            device=parameter.device,
            dtype=parameter.dtype,
            non_blocking=non_blocking,
        )
        if self._inference_channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    def forward(self, x):
        x1, x2, x3 = torch.chunk(x, chunks=3, dim=1)
        f1 = self.conv_f1(x1)
        f2 = self.conv_f2(x2)
        f3 = self.conv_f3(x3)

        f1, f2, f3 = self.hfam((f1, f2, f3), (x1, x2, x3))

        x_input = self.norm_before_backbone(torch.cat((f1, f2, f3), dim=1))
        deep_features = self.forward_features(x_input)
        compressed_features = self.conv_after_body(deep_features)
        fused_features = compressed_features + f2
        return torch.sigmoid(self.conv_last(fused_features))

    def flops(self, h, w):
        flops = 3 * self.conv_f1.in_channels * self.split_dim * 9 * h * w
        flops += self.norm_before_backbone.flops(h, w)
        flops += sum(layer.flops(h, w) for layer in self.layers)
        flops += self.norm.flops(h, w)

        if self.resi_connection == "1conv":
            flops += self.embed_dim * self.split_dim * 9 * h * w
        else:
            flops += self.embed_dim * (self.embed_dim // 4) * 9 * h * w
            flops += (self.embed_dim // 4) * (self.embed_dim // 4) * h * w
            flops += (self.embed_dim // 4) * self.split_dim * 9 * h * w
        flops += self.split_dim * h * w
        flops += self.split_dim * self.conv_last.out_channels * 9 * h * w
        flops += self.hfam.flops(h, w)
        return flops
