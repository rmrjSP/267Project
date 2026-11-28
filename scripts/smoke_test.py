from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.diffusion import GaussianDiffusion
from src.model import SmallUNet


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallUNet(base_channels=16, time_emb_dim=64).to(device).eval()
    diffusion = GaussianDiffusion(timesteps=32, device=device)
    standard = diffusion.sample(model, (2, 3, 32, 32), sampling_steps=8, reuse_interval=1, seed=7)
    reused = diffusion.sample(model, (2, 3, 32, 32), sampling_steps=8, reuse_interval=2, seed=7)
    assert standard.shape == reused.shape == (2, 3, 32, 32)
    assert torch.isfinite(standard).all() and torch.isfinite(reused).all()
    print(f"smoke test passed on {device}; output shape={tuple(standard.shape)}")


if __name__ == "__main__":
    main()
