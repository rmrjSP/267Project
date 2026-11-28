from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def load_batches(directory: Path) -> torch.Tensor:
    tensors = [torch.load(path, map_location="cpu") for path in sorted(directory.glob("*.pt"))]
    if not tensors:
        raise FileNotFoundError(f"No .pt sample batches found in {directory}")
    return torch.cat(tensors, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True)
    parser.add_argument("--reference", default=None, help="Directory containing reference .pt batches")
    parser.add_argument("--data-root", default=None, help="If set, use the CIFAR-10 test set as FID reference")
    args = parser.parse_args()
    samples = load_batches(Path(args.samples))
    result = {"num_samples": int(samples.shape[0]), "channel_mean": samples.mean(dim=(0, 2, 3)).tolist(), "global_std": samples.std().item()}
    reference = load_batches(Path(args.reference)) if args.reference else None
    if args.data_root:
        from torchvision import datasets, transforms
        dataset = datasets.CIFAR10(args.data_root, train=False, download=True, transform=transforms.ToTensor())
        reference = torch.stack([dataset[i][0] * 2 - 1 for i in range(min(len(dataset), len(samples)))])
    if reference is not None:
        result["mean_distance_proxy"] = float((reference.mean(0) - samples[:len(reference)].mean(0)).pow(2).mean().sqrt().item())
        try:
            from torchmetrics.image.fid import FrechetInceptionDistance
            metric = FrechetInceptionDistance(feature=2048, normalize=False)
            metric.update(((reference[:len(samples)] + 1) * 127.5).to(torch.uint8), real=True)
            metric.update(((samples[:len(reference)] + 1) * 127.5).clamp(0, 255).to(torch.uint8), real=False)
            result["fid"] = float(metric.compute().item())
        except Exception as exc:
            result["fid_unavailable"] = str(exc)
    output = Path(args.samples) / "summary.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
