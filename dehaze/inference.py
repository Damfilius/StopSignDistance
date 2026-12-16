"""
MicroDehazeNet — Laptop / Desktop Inference Script
Usage:
    python inference.py --image hazy_photo.jpg                 # single image
    python inference.py --image hazy_photo.jpg --output clean.jpg
    python inference.py --dir hazy_folder/ --output results/   # batch folder
    python inference.py --image hazy.jpg --side-by-side         # side-by-side comparison
    python inference.py --image hazy.jpg --weights fused        # use BN-fused weights

Requirements:
    pip install torch torchvision pillow huggingface_hub

The script auto-downloads the model from Hugging Face Hub on first run.
Works on CPU (any laptop) and GPU if available.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image


# Weight file priority: best checkpoint → BN-fused → standard
WEIGHT_FILES = {
    "best":    "best_model.pth",
    "fused":   "pytorch_model_fused.pth",
    "default": "pytorch_model.pth",
}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model(repo_id="Vive-k-kumar/micro-dehaze-net", device="cpu", weights="best"):
    """Download and load MicroDehazeNet from Hugging Face Hub.
    
    Args:
        weights: Which weights to load.
            "best"    — best_model.pth  (best validation PSNR during training)
            "fused"   — pytorch_model_fused.pth  (BN fused into Conv2d, fastest)
            "default" — pytorch_model.pth  (latest training checkpoint)
            Or a local file path to a .pth file.
    """
    from huggingface_hub import hf_hub_download

    # Download model.py (architecture)
    model_py = hf_hub_download(repo_id=repo_id, filename="model.py")

    # Resolve weight file
    if os.path.isfile(weights):
        # User gave a local path
        weights_path = weights
        print(f"Loading local weights: {weights}")
    elif weights in WEIGHT_FILES:
        filename = WEIGHT_FILES[weights]
        try:
            weights_path = hf_hub_download(repo_id=repo_id, filename=filename)
            print(f"Loading weights: {filename}")
        except Exception:
            # Fallback chain: best → fused → default
            fallback_order = ["best", "fused", "default"]
            weights_path = None
            for key in fallback_order:
                try:
                    fb_file = WEIGHT_FILES[key]
                    weights_path = hf_hub_download(repo_id=repo_id, filename=fb_file)
                    print(f"Fallback — loading: {fb_file}")
                    break
                except Exception:
                    continue
            if weights_path is None:
                raise RuntimeError(f"No weight files found in {repo_id}")
    else:
        raise ValueError(f"Unknown weights '{weights}'. Use: best, fused, default, or a local .pth path")

    # Import the architecture dynamically
    import importlib.util
    spec = importlib.util.spec_from_file_location("model", model_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Instantiate and load weights
    model = mod.MicroDehazeNet(base_channels=24, num_blocks=2)
    state = torch.load(weights_path, map_location=device, weights_only=True)

    # Handle state dict wrapped in a key (e.g. from training checkpoint)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    elif "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    params = sum(p.numel() for p in model.parameters())
    print(f"✓ MicroDehazeNet loaded — {params:,} params on {device}")
    return model


# ---------------------------------------------------------------------------
# Pre/post processing
# ---------------------------------------------------------------------------
def preprocess(image_path, max_size=None):
    """Load image → tensor [1, 3, H, W] in [0, 1]. Optionally cap resolution."""
    img = Image.open(image_path).convert("RGB")
    original_size = img.size  # (W, H)

    if max_size:
        w, h = img.size
        if max(w, h) > max_size:
            scale = max_size / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    tensor = transforms.ToTensor()(img).unsqueeze(0)  # [1, 3, H, W]
    return tensor, original_size


def pad_to_multiple(tensor, multiple=16):
    """Pad spatial dims to nearest multiple (needed for U-Net downsamples)."""
    _, _, h, w = tensor.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h > 0 or pad_w > 0:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
    return tensor, h, w


def postprocess(tensor, orig_h, orig_w):
    """Remove padding and clamp to [0, 1]."""
    tensor = tensor[:, :, :orig_h, :orig_w]
    return tensor.clamp(0, 1)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def dehaze_image(model, image_path, device="cpu", max_size=None):
    """Run dehazing on a single image. Returns output tensor [1, 3, H, W]."""
    tensor, original_size = preprocess(image_path, max_size)
    tensor, orig_h, orig_w = pad_to_multiple(tensor)
    tensor = tensor.to(device)

    t0 = time.perf_counter()
    output = model(tensor)
    dt = time.perf_counter() - t0

    output = postprocess(output, orig_h, orig_w)
    return output, dt, original_size


def save_result(output_tensor, save_path):
    """Save tensor [1, 3, H, W] as image."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    save_image(output_tensor.squeeze(0), save_path)
    print(f"  → Saved: {save_path}")


def save_side_by_side(input_path, output_tensor, save_path):
    """Create a side-by-side comparison image: [hazy | dehazed]."""
    hazy = transforms.ToTensor()(Image.open(input_path).convert("RGB"))
    dehazed = output_tensor.squeeze(0).cpu()

    # Resize hazy to match output if needed
    if hazy.shape != dehazed.shape:
        hazy = F.interpolate(hazy.unsqueeze(0), size=dehazed.shape[1:],
                             mode="bilinear", align_corners=False).squeeze(0)

    combined = torch.cat([hazy, dehazed], dim=2)  # side by side along width
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    save_image(combined, save_path)
    print(f"  → Side-by-side saved: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="MicroDehazeNet — Image Dehazing")
    parser.add_argument("--image", type=str, help="Path to a single hazy image")
    parser.add_argument("--dir", type=str, help="Path to folder of hazy images")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path (file for --image, folder for --dir)")
    parser.add_argument("--side-by-side", action="store_true",
                        help="Save hazy|dehazed comparison")
    parser.add_argument("--max-size", type=int, default=None,
                        help="Cap image resolution (longest edge). E.g. 1024")
    parser.add_argument("--weights", type=str, default="best",
                        choices=["best", "fused", "default"],
                        help="Which weights to load: best (best val PSNR), "
                             "fused (BN-fused, fastest), default (latest checkpoint)")
    parser.add_argument("--device", type=str, default=None,
                        help="Force device (cpu/cuda/mps). Auto-detects if omitted.")
    parser.add_argument("--repo", type=str, default="Vive-k-kumar/micro-dehaze-net",
                        help="HF Hub repo ID")
    args = parser.parse_args()

    if not args.image and not args.dir:
        parser.print_help()
        print("\nError: provide --image or --dir")
        sys.exit(1)

    # Auto-detect device
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Device: {device}")
    model = load_model(repo_id=args.repo, device=device, weights=args.weights)

    # Collect images
    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    if args.image:
        images = [args.image]
    else:
        images = sorted(
            str(p) for p in Path(args.dir).rglob("*")
            if p.suffix.lower() in IMAGE_EXTS
        )
        print(f"Found {len(images)} images in {args.dir}")

    if len(images) == 0:
        print("No images found.")
        sys.exit(1)

    # Process
    total_time = 0
    for i, img_path in enumerate(images):
        print(f"[{i+1}/{len(images)}] {img_path}")
        output, dt, orig_size = dehaze_image(model, img_path, device, args.max_size)
        total_time += dt
        print(f"  Inference: {dt*1000:.1f}ms ({1/dt:.1f} FPS) — {orig_size[0]}×{orig_size[1]}")

        # Determine output path
        if args.output:
            if args.dir:
                # Batch mode: put in output folder with same filename
                out_path = os.path.join(args.output, os.path.basename(img_path))
            else:
                out_path = args.output
        else:
            base, ext = os.path.splitext(img_path)
            out_path = f"{base}_dehazed{ext}"

        save_result(output, out_path)

        if args.side_by_side:
            sbs_base, sbs_ext = os.path.splitext(out_path)
            save_side_by_side(img_path, output, f"{sbs_base}_comparison{sbs_ext}")

    if len(images) > 1:
        avg = total_time / len(images)
        print(f"\n✓ Done — {len(images)} images, avg {avg*1000:.1f}ms/image ({1/avg:.1f} FPS)")


if __name__ == "__main__":
    main()
