from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.diffusion import GaussianDiffusion
from src.model import SmallUNet
from src.utils import resolve_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reuse-interval", type=int, default=1)
    parser.add_argument("--num-images", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = checkpoint["config"]
    device = resolve_device(str(cfg["device"]))
    model = SmallUNet(int(cfg["base_channels"]), int(cfg["time_emb_dim"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    diffusion = GaussianDiffusion(int(cfg["diffusion_steps"]), cfg["beta_start"], cfg["beta_end"], device)
    out = Path(args.out_dir or f"{cfg['output_dir']}/results/samples_interval_{args.reuse_interval}")
    out.mkdir(parents=True, exist_ok=True)
    remaining, index = args.num_images, 0
    while remaining:
        batch = min(remaining, args.batch_size)
        images = diffusion.sample(model, (batch, 3, 32, 32), int(cfg["sampling_steps"]), args.reuse_interval, seed=1000 + index)
        save_image((images + 1) / 2, out / f"batch_{index:04d}.png", nrow=8)
        torch.save(images.cpu(), out / f"batch_{index:04d}.pt")
        index += 1
        remaining -= batch
    print(f"saved {args.num_images} images to {out}")


if __name__ == "__main__":
    main()
