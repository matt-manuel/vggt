# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install core deps (inference only)
uv sync

# Install demo deps (gradio, viser, lightglue, etc.)
uv sync --extra demo

# Install COLMAP export deps (pycolmap, pyceres)
uv sync --extra colmap

# Run the quick inference smoke test
uv run python test-fridge.py

# Run the Gradio web demo (serves at http://localhost:7860)
uv run python demo_gradio.py

# Run the Viser 3D viewer
uv run python demo_viser.py --image_folder path/to/images

# Export to COLMAP format
uv run python demo_colmap.py --scene_dir /YOUR/SCENE_DIR/

# Training (Linux, multi-GPU via DDP — not for macOS)
cd training && torchrun --nproc_per_node=4 launch.py
```

## Apple Silicon (MPS) Notes

`PYTORCH_ENABLE_MPS_FALLBACK=1` must be set before importing torch — `test-fridge.py` and inference scripts do this already. Use `float32` on MPS (not `float16`): some ops fall back to CPU and the dtype mismatch crashes otherwise. `autocast` is only valid for `device == "cuda"`.

The device selection pattern used in this repo:

```python
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch
from contextlib import nullcontext

if torch.cuda.is_available():
    device, dtype = "cuda", torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
elif torch.backends.mps.is_available():
    device, dtype = "mps", torch.float32
else:
    device, dtype = "cpu", torch.float32

autocast_ctx = torch.amp.autocast(device_type=device, dtype=dtype) if device == "cuda" else nullcontext()
```

## Architecture

### Model (`vggt/models/`)

`VGGT` (`vggt/models/vggt.py`) is a thin container with two parts:

1. **`Aggregator`** (`vggt/models/aggregator.py`) — the backbone. Runs alternating *frame-level* and *global* attention across a sequence of images, producing `aggregated_tokens_list` (one tensor per transformer stage). Internally uses DINOv2-style ViT blocks from `vggt/layers/`.

2. **Four prediction heads**, each consuming `aggregated_tokens_list`:
   - `CameraHead` — predicts 9-DoF pose encoding `[B, S, 9]` (absolute translation + quaternion rotation + FoV)
   - `DPTHead` (depth) — predicts depth maps `[B, S, H, W, 1]` + confidence
   - `DPTHead` (point) — predicts 3D world-coordinate maps `[B, S, H, W, 3]` + confidence
   - `TrackHead` — predicts 2D point tracks across frames (only runs when `query_points` is provided)

The model can be run with a subset of heads by passing `enable_camera/depth/point/track=False` to `__init__`.

### Input/Output contract

- Input images: `[S, 3, H, W]` or `[B, S, 3, H, W]`, float, values in `[0, 1]`
- Dimensions must be divisible by 14 (patch size). Standard inference target is 518px wide (= 37 × 14)
- `load_and_preprocess_images()` in `vggt/utils/load_fn.py` handles resizing/padding; use `mode="crop"` (default) or `mode="pad"`
- Camera poses follow **OpenCV camera-from-world** convention (`[R|t]`, x-right, y-down, z-forward)
- `pose_encoding_to_extri_intri()` in `vggt/utils/pose_enc.py` converts the 9-DoF pose encoding to explicit extrinsic/intrinsic matrices

### Layers (`vggt/layers/`)

Standard DINOv2-style ViT components: `PatchEmbed`, `Block`, `Attention`, `SwiGLU FFN`, `RoPE` (2D rotary embeddings), `DropPath`, `LayerScale`. `vision_transformer.py` provides `vit_small/base/large/giant2` factory functions.

### Training (`training/`)

Uses **Hydra** for config (`training/config/default.yaml`), **DDP** via `torchrun`, and a custom `ComposedDataset` that mixes Co3D and VKitti with configurable sampling ratios via `len_train`. Training is Linux/multi-GPU only — the pixi config in `pyproject.toml` targets `linux-64`. Configure `CO3D_DIR`, `CO3D_ANNOTATION_DIR`, and `resume_checkpoint_path` in the yaml before running.

### Dependency (`vggt/dependency/`)

Vendored VGGSfM tracker code used by `TrackHead`. Do not modify unless updating the tracker.

## Gradio Demo Gotcha

`share=True` downloads an `frpc` reverse-proxy binary which endpoint security tools (CrowdStrike etc.) will quarantine. The local fork sets `share=False` — demo serves at `http://localhost:7860` only.
