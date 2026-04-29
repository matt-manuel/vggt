import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from contextlib import nullcontext
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

# Device priority: CUDA > MPS (Apple Silicon GPU) > CPU
if torch.cuda.is_available():
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
elif torch.backends.mps.is_available():
    device = "mps"
    dtype = torch.float32  # float16 clashes with float32 CPU-fallback tensors; float32 still fast on M2 GPU
else:
    device = "cpu"
    dtype = torch.float32

# Initialize the model and load the pretrained weights.
# This will automatically download the model weights the first time it's run, which may take a while.
model = VGGT.from_pretrained("facebook/VGGT-1B").to(device=device, dtype=dtype)

# Load and preprocess example images (replace with your own image paths)
image_names = ["examples/fridge/fridge1.png", "examples/fridge/fridge1.png"]
images = load_and_preprocess_images(image_names).to(device=device, dtype=dtype)

autocast_ctx = (
    torch.amp.autocast(device_type=device, dtype=dtype)
    if device == "cuda"
    else nullcontext()
)
with torch.no_grad():
    with autocast_ctx:
        # Predict attributes including cameras, depth maps, and point maps.
        predictions = model(images)