# Offline Foreground Radiance Banks (HDF5)

Download the pre-built HDF5 foreground banks from **[Google Drive](https://drive.google.com/drive/folders/1qnZ1CnQ3bUXOZ-JaTH9eyTajnL_uczBU?usp=sharing)** and place the `.h5` files in this directory (`hbs/foreground_banks/`).

Each file stores 2,000 boundary-centered $160 \times 160$ linear-HDR foreground crops and binary masks extracted strictly from the **training split** of the corresponding benchmark dataset using frozen Grounding DINO and SAM 2 with morphological and visual screening.

## Released Files

| File | Benchmark | Source Split | Patches | Patch Size | Unique Scenes | Unique Instances | Size | SHA-256 (prefix) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Kalantari_FGSubPatches_160.h5` | Kalantari's | Training | 2,000 | $160 \times 160$ | 73 | 73 | 183.6 MB | `bfb7d5f71981d965` |
| `Tel_FGSubPatches_160.h5` | Tel's | Training | 2,000 | $160 \times 160$ | 53 | 61 | 185.9 MB | `10a0a7e56b158221` |
| `Hu_FGSubPatches_160.h5` | Hu's | Training | 2,000 | $160 \times 160$ | 58 | 59 | 162.0 MB | `b75842508cd1f359` |

Full SHA-256 checksums:

```text
bfb7d5f71981d96542fe6b394468c7f73814bc777b77faa558560bc2111fb242  Kalantari_FGSubPatches_160.h5
10a0a7e56b15822150e813e464f37d8a21027bf6bcee7c41a167427ef9feedb0  Tel_FGSubPatches_160.h5
b75842508cd1f359d2f88d046e5e63da5aa1918b622dba5e79af839ebcbf091f  Hu_FGSubPatches_160.h5
```

## HDF5 Schema

### Root Attributes

- `dataset`: Benchmark name (`"Kalantari"`, `"Tel"`, or `"Hu"`)
- `split`: Source split (`"Training"`)
- `num_patches`: Number of stored crops (`2000`)
- `patch_size`: Stored spatial crop size (`160`)
- `center_size`: Central evaluation crop size used to compute foreground occupancy (`128`)
- `color_order`: Channel order of `hdr_patches` (`"RGB"`)
- `mask_format`: Encoding of `mask_patches` (`"uint8 binary (0 or 255)"`)

### Datasets

| Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `hdr_patches` | `(2000, 160, 160, 3)` | `float16` | Linear-domain RGB HDR foreground crops in $[0, 1]$ (gzip-compressed) |
| `mask_patches` | `(2000, 160, 160)` | `uint8` | Binary foreground masks with values `{0, 255}` (gzip-compressed) |
| `scene_name` | `(2000,)` | UTF-8 string | Source training scene identifier (e.g., `048`, `scene_0050_2`) |
| `instance_id` | `(2000,)` | `int32` | Instance index within the source training scene |
| `center_xy` | `(2000, 2)` | `int32` | Crop center `(x, y)` in pixel coordinates of the source HDR reference |
| `bbox_xyxy` | `(2000, 4)` | `float32` | Source instance bounding box `(x1, y1, x2, y2)` in the source image |
| `fg_ratio_center` | `(2000,)` | `float32` | Foreground mask occupancy ratio within the central $128 \times 128$ region |
| `class_name` | `(2000,)` | UTF-8 string | Detected foreground category label (e.g., `person`, `humanoid robot`) |
| `dino_score` | `(2000,)` | `float32` | Grounding DINO detection confidence score |
| `sam_score` | `(2000,)` | `float32` | SAM 2 mask prediction score |

## Reading Example

```python
import h5py

with h5py.File("hbs/foreground_banks/Kalantari_FGSubPatches_160.h5", "r") as f:
    hdr = f["hdr_patches"][0]           # (160, 160, 3), float16, linear RGB
    mask = f["mask_patches"][0] >= 128  # (160, 160), bool
    scene = f["scene_name"][0].decode("utf-8")
    cx, cy = f["center_xy"][0]
    print(f"Scene {scene}, crop center=({cx}, {cy}), fg_ratio={f['fg_ratio_center'][0]:.3f}")
```

For online training integration with HBS, pass the `.h5` path directly to `hbs.ForegroundRadianceLibrary(path, patch_size=128)`.
