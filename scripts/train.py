from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import make_loaders
from src.diffusion import GaussianDiffusion
from src.model import SmallUNet
from src.utils import load_config, resolve_device, save_json, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cifar10_small.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(int(cfg["seed"]))
    device = resolve_device(str(cfg["device"]))
    output = Path(cfg["output_dir"])
    checkpoints = output / "checkpoints"
    results = output / "results"
    checkpoints.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, _ = make_loaders(cfg["data_root"], int(cfg["batch_size"]), int(cfg["num_workers"]), int(cfg["seed"]))
    model = SmallUNet(int(cfg["base_channels"]), int(cfg["time_emb_dim"])).to(device)
    diffusion = GaussianDiffusion(int(cfg["diffusion_steps"]), cfg["beta_start"], cfg["beta_end"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    best_val = float("inf")
    step = 0
    history = []
    for epoch in range(int(cfg["epochs"])):
        model.train()
        for images, _ in tqdm(train_loader, desc=f"epoch {epoch + 1}"):
            images = images.to(device, non_blocking=True)
            t = torch.randint(0, diffusion.timesteps, (images.shape[0],), device=device)
            noisy, noise = diffusion.q_sample(images, t)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                pred, _ = model(noisy, t)
                loss = F.mse_loss(pred, noise)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step % int(cfg["log_every"]) == 0:
                history.append({"step": step, "epoch": epoch, "train_loss": float(loss.item())})
            if step >= int(cfg["max_steps"]):
                break
        model.eval()
        val_loss = 0.0
        count = 0
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(device, non_blocking=True)
                t = torch.randint(0, diffusion.timesteps, (images.shape[0],), device=device)
                noisy, noise = diffusion.q_sample(images, t)
                pred, _ = model(noisy, t)
                val_loss += F.mse_loss(pred, noise, reduction="sum").item()
                count += images.numel()
                if count >= 5_000_000:
                    break
        val_loss /= max(count, 1)
        checkpoint = {"model": model.state_dict(), "config": cfg, "epoch": epoch, "step": step, "val_loss": val_loss}
        torch.save(checkpoint, checkpoints / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(checkpoint, checkpoints / "best.pt")
        save_json(results / "training_history.json", {"config": cfg, "device": str(device), "history": history, "best_val_loss": best_val})
        if step >= int(cfg["max_steps"]):
            break
    print(f"training complete: step={step}, best_val_loss={best_val:.6f}, device={device}")


if __name__ == "__main__":
    main()
