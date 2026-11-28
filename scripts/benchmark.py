from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.diffusion import GaussianDiffusion
from src.model import SmallUNet
from src.utils import device_synchronize, resolve_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = checkpoint["config"]
    device = resolve_device(str(cfg["device"]))
    model = SmallUNet(int(cfg["base_channels"]), int(cfg["time_emb_dim"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    diffusion = GaussianDiffusion(int(cfg["diffusion_steps"]), cfg["beta_start"], cfg["beta_end"], device)
    results = []
    for interval in (1, 2, 4):
        diffusion.sample(model, (args.batch_size, 3, 32, 32), int(cfg["sampling_steps"]), interval, seed=123)
        times = []
        for repetition in range(args.repetitions):
            device_synchronize(device)
            start = time.perf_counter()
            diffusion.sample(model, (args.batch_size, 3, 32, 32), int(cfg["sampling_steps"]), interval, seed=123 + repetition)
            device_synchronize(device)
            times.append(time.perf_counter() - start)
        results.append({"reuse_interval": interval, "times_seconds": times, "mean_seconds": sum(times) / len(times), "batch_size": args.batch_size, "sampling_steps": int(cfg["sampling_steps"]), "encoder_calls_per_sample": math.ceil(int(cfg["sampling_steps"]) / interval), "device": str(device)})
    path = Path(cfg["output_dir"]) / "results" / "benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
