"""
MicroDehazeNet Training Script
Train a lightweight dehazing model on Haze4K dataset for real-time Jetson deployment.

Based on:
- gUNet-T architecture (arxiv:2209.11448)
- NAFNet SimpleGate (arxiv:2204.04676)
- Training recipe from gUNet: Adam, cosine LR, L1 loss, mixed precision

Dataset: Haze4K (3000 train / 1000 test pairs) from fancongyi/Dehazing on HF Hub
"""

import os
import sys
import time
import math
import random
import zipfile
import glob
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np

# Import model
from model import MicroDehazeNet, count_params

# Try trackio
try:
    import trackio
    HAS_TRACKIO = True
except ImportError:
    HAS_TRACKIO = False
    print("Warning: trackio not available, logging to stdout only")


# ============================================================
# Dataset
# ============================================================

class Haze4KDataset(Dataset):
    """Haze4K dataset: paired hazy/clean images.
    Pairing: hazy image 'A_B_C.png' maps to clear image 'A.png'
    """
    def __init__(self, hazy_dir, clear_dir, patch_size=256, is_train=True):
        self.hazy_dir = hazy_dir
        self.clear_dir = clear_dir
        self.patch_size = patch_size
        self.is_train = is_train

        self.hazy_files = sorted(glob.glob(os.path.join(hazy_dir, '*.*')))
        print(f"Found {len(self.hazy_files)} hazy images in {hazy_dir}")

        self.pairs = []
        for hazy_path in self.hazy_files:
            hazy_name = os.path.basename(hazy_path)
            clear_name_parts = hazy_name.split('_')
            clear_name_v1 = clear_name_parts[0] + os.path.splitext(hazy_name)[1]
            clear_path_v1 = os.path.join(clear_dir, clear_name_v1)
            clear_path_v2 = os.path.join(clear_dir, hazy_name)

            if os.path.exists(clear_path_v1):
                self.pairs.append((hazy_path, clear_path_v1))
            elif os.path.exists(clear_path_v2):
                self.pairs.append((hazy_path, clear_path_v2))
            else:
                base = clear_name_parts[0]
                for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
                    p = os.path.join(clear_dir, base + ext)
                    if os.path.exists(p):
                        self.pairs.append((hazy_path, p))
                        break

        print(f"Matched {len(self.pairs)} hazy-clear pairs")

    def __len__(self):
        return len(self.pairs)

    def _augment(self, hazy, clear):
        i, j, h, w = self._get_random_crop_params(hazy, self.patch_size)
        hazy = TF.crop(hazy, i, j, h, w)
        clear = TF.crop(clear, i, j, h, w)

        if random.random() > 0.5:
            hazy = TF.hflip(hazy)
            clear = TF.hflip(clear)

        if random.random() > 0.5:
            hazy = TF.vflip(hazy)
            clear = TF.vflip(clear)

        angle = random.choice([0, 90, 180, 270])
        if angle > 0:
            hazy = TF.rotate(hazy, angle)
            clear = TF.rotate(clear, angle)

        return hazy, clear

    @staticmethod
    def _get_random_crop_params(img, output_size):
        w, h = img.size
        if h < output_size or w < output_size:
            scale = max(output_size / h, output_size / w) * 1.1
            h, w = int(h * scale), int(w * scale)
        th = tw = output_size
        i = random.randint(0, max(0, h - th))
        j = random.randint(0, max(0, w - tw))
        return i, j, th, tw

    def __getitem__(self, idx):
        hazy_path, clear_path = self.pairs[idx]

        hazy = Image.open(hazy_path).convert('RGB')
        clear = Image.open(clear_path).convert('RGB')

        if hazy.size != clear.size:
            clear = clear.resize(hazy.size, Image.BICUBIC)

        if self.is_train:
            w, h = hazy.size
            if h < self.patch_size or w < self.patch_size:
                scale = max(self.patch_size / h, self.patch_size / w) * 1.1
                new_h, new_w = int(h * scale), int(w * scale)
                hazy = hazy.resize((new_w, new_h), Image.BICUBIC)
                clear = clear.resize((new_w, new_h), Image.BICUBIC)
            hazy, clear = self._augment(hazy, clear)
        else:
            hazy = hazy.resize((self.patch_size, self.patch_size), Image.BICUBIC)
            clear = clear.resize((self.patch_size, self.patch_size), Image.BICUBIC)

        hazy = TF.to_tensor(hazy)
        clear = TF.to_tensor(clear)

        return hazy, clear


# ============================================================
# Metrics
# ============================================================

def compute_psnr(pred, target, max_val=1.0):
    """Compute PSNR between two tensors."""
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return torch.tensor(100.0)
    return 10 * torch.log10(max_val ** 2 / mse)


def compute_ssim(pred, target, window_size=11):
    """Simplified SSIM computation."""
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu_pred = F.avg_pool2d(pred, window_size, stride=1, padding=window_size // 2)
    mu_target = F.avg_pool2d(target, window_size, stride=1, padding=window_size // 2)

    mu_pred_sq = mu_pred ** 2
    mu_target_sq = mu_target ** 2
    mu_pred_target = mu_pred * mu_target

    sigma_pred_sq = F.avg_pool2d(pred ** 2, window_size, stride=1, padding=window_size // 2) - mu_pred_sq
    sigma_target_sq = F.avg_pool2d(target ** 2, window_size, stride=1, padding=window_size // 2) - mu_target_sq
    sigma_pred_target = F.avg_pool2d(pred * target, window_size, stride=1, padding=window_size // 2) - mu_pred_target

    ssim_map = ((2 * mu_pred_target + C1) * (2 * sigma_pred_target + C2)) / \
               ((mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2))

    return ssim_map.mean()


# ============================================================
# Charbonnier Loss (from gUNet/DEA-Net papers)
# ============================================================

class CharbonnierLoss(nn.Module):
    """Charbonnier loss: sqrt(diff^2 + eps^2). Smoother than L1 near zero."""
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        return torch.mean(torch.sqrt(diff ** 2 + self.eps ** 2))


# ============================================================
# Training
# ============================================================

def download_and_extract_dataset(data_root):
    """Download Haze4K from HF Hub and extract."""
    haze4k_dir = os.path.join(data_root, 'Haze4K')

    if os.path.exists(haze4k_dir):
        contents = os.listdir(haze4k_dir)
        if len(contents) > 0:
            print(f"Dataset already exists at {haze4k_dir}")
            return haze4k_dir

    os.makedirs(data_root, exist_ok=True)
    zip_path = os.path.join(data_root, 'Haze4K.zip')

    if not os.path.exists(zip_path):
        print("Downloading Haze4K dataset from HF Hub...")
        from huggingface_hub import hf_hub_download
        zip_path = hf_hub_download(
            repo_id="fancongyi/Dehazing",
            filename="Haze4K.zip",
            repo_type="dataset",
            local_dir=data_root,
            token=os.environ.get("HF_TOKEN", None)
        )
        print(f"Downloaded to {zip_path}")

    print("Extracting Haze4K...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        # Skip __MACOSX entries during extraction (macOS zip artifacts)
        members = [m for m in z.namelist() if not m.startswith('__MACOSX')]
        z.extractall(data_root, members=members)
    print(f"Extracted to {data_root}")

    # Clean up __MACOSX if it somehow already exists
    macosx_dir = os.path.join(data_root, '__MACOSX')
    if os.path.exists(macosx_dir):
        import shutil
        shutil.rmtree(macosx_dir)
        print("Cleaned up __MACOSX directory")

    return haze4k_dir


def find_data_dirs(base_dir):
    """Auto-discover the hazy/clear directories inside the dataset.
    Skips __MACOSX and other junk directories from zip extraction."""
    result = {'train_hazy': None, 'train_clear': None, 'test_hazy': None, 'test_clear': None}

    SKIP_DIRS = {'__macosx', '.ds_store', '__pycache__', '.git'}

    for root, dirs, files in os.walk(base_dir):
        dirs[:] = [d for d in dirs if d.lower() not in SKIP_DIRS and not d.startswith('.')]

        lower_dirs = {d.lower(): d for d in dirs}

        if 'train' in lower_dirs:
            train_dir = os.path.join(root, lower_dirs['train'])
            for sub_root, sub_dirs, _ in os.walk(train_dir):
                sub_dirs[:] = [d for d in sub_dirs if d.lower() not in SKIP_DIRS]
                sub_lower = {d.lower(): d for d in sub_dirs}
                for hazy_name in ['hazy', 'haze', 'input', 'hazed']:
                    if hazy_name in sub_lower:
                        result['train_hazy'] = os.path.join(sub_root, sub_lower[hazy_name])
                for clear_name in ['clear', 'gt', 'clean', 'target', 'dehazed']:
                    if clear_name in sub_lower:
                        result['train_clear'] = os.path.join(sub_root, sub_lower[clear_name])
                if result['train_hazy'] and result['train_clear']:
                    break

        if 'test' in lower_dirs:
            test_dir = os.path.join(root, lower_dirs['test'])
            for sub_root, sub_dirs, _ in os.walk(test_dir):
                sub_dirs[:] = [d for d in sub_dirs if d.lower() not in SKIP_DIRS]
                sub_lower = {d.lower(): d for d in sub_dirs}
                for hazy_name in ['hazy', 'haze', 'input', 'hazed']:
                    if hazy_name in sub_lower:
                        result['test_hazy'] = os.path.join(sub_root, sub_lower[hazy_name])
                for clear_name in ['clear', 'gt', 'clean', 'target', 'dehazed']:
                    if clear_name in sub_lower:
                        result['test_clear'] = os.path.join(sub_root, sub_lower[clear_name])
                if result['test_hazy'] and result['test_clear']:
                    break

    return result


def export_onnx(model_fused, device, save_dir):
    """Export ONNX model with auto-install of onnxscript if needed.
    Returns True on success, False on failure (never raises)."""
    onnx_path = os.path.join(save_dir, 'micro_dehaze_net.onnx')
    dummy_input = torch.randn(1, 3, 512, 512).to(device)

    # PyTorch 2.x requires onnxscript — try to install if missing
    try:
        import onnxscript  # noqa: F401
    except ImportError:
        print("onnxscript not found, installing...")
        import subprocess
        try:
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install', '-q', 'onnxscript', 'onnx'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            print("onnxscript installed successfully")
        except Exception as e:
            print(f"WARNING: Could not install onnxscript ({e})")
            print("ONNX export skipped — PyTorch weights still saved. You can export later with:")
            print("  pip install onnxscript onnx")
            print("  python -c \"import torch; from model import MicroDehazeNet; ...\"")
            return False

    try:
        torch.onnx.export(
            model_fused, dummy_input, onnx_path,
            input_names=['hazy_input'],
            output_names=['dehazed_output'],
            dynamic_axes={
                'hazy_input': {0: 'batch', 2: 'height', 3: 'width'},
                'dehazed_output': {0: 'batch', 2: 'height', 3: 'width'}
            },
            opset_version=17,
            do_constant_folding=True,
        )
        onnx_size = os.path.getsize(onnx_path) / 1e6
        print(f"ONNX model saved: {onnx_path} ({onnx_size:.1f} MB)")
        return True
    except Exception as e:
        print(f"WARNING: ONNX export failed ({e})")
        print("PyTorch weights are saved — you can export ONNX manually later.")
        return False


def train():
    # ============ Config ============
    BASE_CHANNELS = 24  # N=24: 0.996M params, 6.55 GMACs @512x512
    NUM_BLOCKS = 2

    EPOCHS = 500
    BATCH_SIZE = 16
    PATCH_SIZE = 256
    LR = 2e-4
    LR_MIN = 1e-6
    WARMUP_EPOCHS = 10
    WEIGHT_DECAY = 0.0
    GRAD_CLIP = 1.0

    DATA_ROOT = '/app/data'
    NUM_WORKERS = 4

    HUB_MODEL_ID = os.environ.get("HUB_MODEL_ID", "Vive-k-kumar/micro-dehaze-net")
    PUSH_TO_HUB = True
    SAVE_DIR = '/app/checkpoints'
    os.makedirs(SAVE_DIR, exist_ok=True)

    # ============ Device ============
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ============ Trackio ============
    if HAS_TRACKIO:
        trackio.init(
            project="micro-dehaze-net",
            name=f"haze4k-N{BASE_CHANNELS}-B{NUM_BLOCKS}-ep{EPOCHS}",
        )
        print("Trackio initialized")

    # ============ Data ============
    print("\n=== Setting up dataset ===")
    dataset_dir = download_and_extract_dataset(DATA_ROOT)

    data_dirs = find_data_dirs(DATA_ROOT)
    print(f"Discovered directories: {data_dirs}")

    if not data_dirs['train_hazy'] or not data_dirs['train_clear']:
        print("ERROR: Could not find train hazy/clear directories!")
        sys.exit(1)

    train_dataset = Haze4KDataset(
        data_dirs['train_hazy'], data_dirs['train_clear'],
        patch_size=PATCH_SIZE, is_train=True
    )

    test_dataset = None
    if data_dirs['test_hazy'] and data_dirs['test_clear']:
        test_dataset = Haze4KDataset(
            data_dirs['test_hazy'], data_dirs['test_clear'],
            patch_size=PATCH_SIZE, is_train=False
        )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )

    test_loader = None
    if test_dataset:
        test_loader = DataLoader(
            test_dataset, batch_size=4, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=True
        )

    print(f"Train: {len(train_dataset)} pairs, {len(train_loader)} batches/epoch")
    if test_dataset:
        print(f"Test: {len(test_dataset)} pairs")

    # ============ Model ============
    model = MicroDehazeNet(base_channels=BASE_CHANNELS, num_blocks=NUM_BLOCKS).to(device)
    print(f"\nModel: MicroDehazeNet (N={BASE_CHANNELS}, blocks={NUM_BLOCKS})")
    print(f"Parameters: {count_params(model):,}")

    # ============ Loss, Optimizer, Scheduler ============
    criterion = CharbonnierLoss(eps=1e-3)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, betas=(0.9, 0.999), weight_decay=WEIGHT_DECAY
    )

    total_steps = EPOCHS * len(train_loader)
    warmup_steps = WARMUP_EPOCHS * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(LR_MIN / LR, 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Mixed precision (new API)
    scaler = GradScaler('cuda')

    # ============ Training Loop ============
    best_psnr = 0
    global_step = 0

    print(f"\n{'='*60}")
    print(f"Starting training: {EPOCHS} epochs, {total_steps} total steps")
    print(f"{'='*60}\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0
        epoch_start = time.time()

        # Freeze BN in last 20% of training (from gUNet paper)
        if epoch > int(EPOCHS * 0.8):
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

        for batch_idx, (hazy, clean) in enumerate(train_loader):
            hazy = hazy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast('cuda'):
                pred = model(hazy)
                loss = criterion(pred, clean)

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % 50 == 0:
                lr = optimizer.param_groups[0]['lr']
                print(f"[Epoch {epoch}/{EPOCHS}] Step {global_step}/{total_steps} | "
                      f"Loss: {loss.item():.6f} | LR: {lr:.2e}")

                if HAS_TRACKIO:
                    trackio.log({
                        "train/loss": loss.item(),
                        "train/lr": lr,
                        "train/epoch": epoch,
                    }, step=global_step)

        epoch_time = time.time() - epoch_start
        avg_loss = epoch_loss / len(train_loader)

        print(f"\nEpoch {epoch}/{EPOCHS} | Avg Loss: {avg_loss:.6f} | "
              f"Time: {epoch_time:.1f}s | LR: {optimizer.param_groups[0]['lr']:.2e}")

        if HAS_TRACKIO:
            trackio.log({
                "train/epoch_loss": avg_loss,
                "train/epoch_time": epoch_time,
            }, step=global_step)

        # ============ Validation ============
        if (epoch % 10 == 0 or epoch == 1) and test_loader is not None:
            model.eval()
            val_psnr = 0
            val_ssim = 0
            val_count = 0

            with torch.no_grad():
                for hazy, clean in test_loader:
                    # Run validation in FP32 to avoid NaN in metrics
                    hazy = hazy.to(device).float()
                    clean = clean.to(device).float()

                    pred = model(hazy)
                    pred = pred.clamp(0, 1)

                    for i in range(pred.shape[0]):
                        p = pred[i:i+1]
                        c = clean[i:i+1]
                        psnr_val = compute_psnr(p, c).item()
                        ssim_val = compute_ssim(p, c).item()
                        # Skip NaN values (can happen on degenerate patches)
                        if not (math.isnan(psnr_val) or math.isnan(ssim_val)):
                            val_psnr += psnr_val
                            val_ssim += ssim_val
                            val_count += 1

            avg_psnr = val_psnr / max(val_count, 1)
            avg_ssim = val_ssim / max(val_count, 1)

            print(f"  Val PSNR: {avg_psnr:.2f} dB | Val SSIM: {avg_ssim:.4f}")

            if HAS_TRACKIO:
                trackio.log({
                    "val/psnr": avg_psnr,
                    "val/ssim": avg_ssim,
                }, step=global_step)

            if avg_psnr > best_psnr:
                best_psnr = avg_psnr
                save_path = os.path.join(SAVE_DIR, 'best_model.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'psnr': avg_psnr,
                    'ssim': avg_ssim,
                    'config': {
                        'base_channels': BASE_CHANNELS,
                        'num_blocks': NUM_BLOCKS,
                    }
                }, save_path)
                print(f"  New best model saved (PSNR: {avg_psnr:.2f})")

        if epoch % 50 == 0:
            ckpt_path = os.path.join(SAVE_DIR, f'checkpoint_ep{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_psnr': best_psnr,
                'config': {
                    'base_channels': BASE_CHANNELS,
                    'num_blocks': NUM_BLOCKS,
                }
            }, ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path}")

    # ============ Final Save & Export ============
    print(f"\n{'='*60}")
    print(f"Training complete! Best PSNR: {best_psnr:.2f} dB")
    print(f"{'='*60}")

    best_ckpt = torch.load(os.path.join(SAVE_DIR, 'best_model.pth'), map_location=device)
    model.load_state_dict(best_ckpt['model_state_dict'])
    model.eval()

    print("\nFusing BatchNorm layers for inference...")
    model_fused = fuse_bn(model)

    # Save PyTorch weights FIRST (before ONNX, so they're never lost)
    torch.save(model.state_dict(), os.path.join(SAVE_DIR, 'pytorch_model.pth'))
    torch.save(model_fused.state_dict(), os.path.join(SAVE_DIR, 'pytorch_model_fused.pth'))
    print("PyTorch weights saved (pytorch_model.pth + pytorch_model_fused.pth)")

    # ONNX export (non-fatal — auto-installs onnxscript if needed)
    print("\nExporting ONNX model...")
    export_onnx(model_fused, device, SAVE_DIR)

    # ============ Push to Hub ============
    if PUSH_TO_HUB:
        print(f"\nPushing model to Hub: {HUB_MODEL_ID}")
        from huggingface_hub import HfApi
        import json, shutil

        api = HfApi()
        try:
            api.create_repo(repo_id=HUB_MODEL_ID, exist_ok=True)
        except Exception as e:
            print(f"Repo creation note: {e}")

        with open(os.path.join(SAVE_DIR, 'config.json'), 'w') as f:
            json.dump({
                'architecture': 'MicroDehazeNet',
                'base_channels': BASE_CHANNELS,
                'num_blocks': NUM_BLOCKS,
                'params': count_params(model),
                'best_psnr': best_psnr,
                'best_ssim': best_ckpt.get('ssim', 0),
                'training_dataset': 'Haze4K',
                'training_epochs': EPOCHS,
            }, f, indent=2)

        shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.py'),
                     os.path.join(SAVE_DIR, 'model.py'))

        try:
            api.upload_folder(
                folder_path=SAVE_DIR,
                repo_id=HUB_MODEL_ID,
                repo_type="model",
            )
            print(f"✓ Model pushed to https://huggingface.co/{HUB_MODEL_ID}")
        except Exception as e:
            print(f"WARNING: Push to Hub failed ({e})")
            print("Trained weights are saved locally in:", SAVE_DIR)
            print("Upload manually with:")
            print(f"  huggingface-cli upload {HUB_MODEL_ID} {SAVE_DIR}")

    # ============ Benchmark ============
    print("\n=== Inference Speed Benchmark ===")
    model_fused = model_fused.to(device)
    model_fused.eval()

    with torch.no_grad():
        dummy = torch.randn(1, 3, 512, 512).to(device)
        for _ in range(10):
            _ = model_fused(dummy)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        times = []
        for _ in range(100):
            start = time.time()
            _ = model_fused(dummy)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.time() - start)

        avg_time = np.mean(times) * 1000
        std_time = np.std(times) * 1000
        fps = 1000 / avg_time

        print(f"Input: 512x512")
        print(f"Avg inference: {avg_time:.2f} +/- {std_time:.2f} ms")
        print(f"FPS: {fps:.1f}")

    if HAS_TRACKIO:
        trackio.log({
            "inference/avg_ms": avg_time,
            "inference/fps": fps,
        }, step=global_step)


def fuse_bn(model):
    """Fuse BN->Conv pairs for faster inference."""
    import copy
    model_fused = copy.deepcopy(model)
    model_fused.eval()

    fuse_count = 0

    for name, module in model_fused.named_modules():
        if hasattr(module, 'norm') and hasattr(module, 'pw_expand'):
            bn = module.norm
            conv = module.pw_expand

            if not isinstance(bn, nn.BatchNorm2d):
                continue

            factor = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            offset = bn.bias - bn.running_mean * factor

            w = conv.weight.data
            new_w = w * factor.reshape(1, -1, 1, 1)
            conv.weight = nn.Parameter(new_w)

            b = conv.bias.data if conv.bias is not None else torch.zeros(conv.out_channels, device=w.device)
            new_b = (w.sum(dim=(2, 3)) @ offset) + b
            conv.bias = nn.Parameter(new_b)

            module.norm = nn.Identity()
            fuse_count += 1

    print(f"Fused {fuse_count} BN->Conv pairs")
    return model_fused


if __name__ == '__main__':
    train()
