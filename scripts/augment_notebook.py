from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "notebooks" / "ddpm_feature_reuse_demo.ipynb"
nb = json.loads(path.read_text(encoding="utf-8"))


def markdown(text: str):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


quality_code = '''# Optional quantitative quality evaluation
# Set RUN_QUALITY_EVAL = True only after the training and sampling cells finish.
RUN_QUALITY_EVAL = False
N_QUALITY = 1000

if RUN_QUALITY_EVAL:
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        quality_results = {}
        reference_set = datasets.CIFAR10(DATA_ROOT, train=False, download=True, transform=transforms.ToTensor())
        reference = torch.stack([reference_set[i][0] for i in range(min(N_QUALITY, len(reference_set)))]).to(DEVICE)
        for interval in (1, 2, 4):
            generated = diffusion.sample(model, (reference.shape[0], 3, 32, 32), SAMPLING_STEPS, interval, seed=7000 + interval)
            metric = FrechetInceptionDistance(feature=2048, normalize=False).to(DEVICE)
            metric.update((reference * 255).clamp(0, 255).to(torch.uint8), real=True)
            metric.update((((generated + 1) / 2) * 255).clamp(0, 255).to(torch.uint8), real=False)
            quality_results[interval] = float(metric.compute().item())
        print('FID results:', quality_results)
    except Exception as exc:
        print('FID/KID unavailable:', repr(exc))
        print('Use the repository evaluation script and report the fallback proxy explicitly.')
else:
    print('Quality evaluation is disabled. Set RUN_QUALITY_EVAL = True for the 1,000-image FID run.')
'''

cells = nb["cells"]
if not any("Project objective" in "".join(c.get("source", [])) for c in cells if c.get("cell_type") == "markdown"):
    cells.insert(1, markdown("""## Project objective

This notebook studies whether reusing UNet encoder features across adjacent denoising steps reduces DDPM sampling time while preserving image quality. It is a compact CIFAR-10 adaptation of DDPM and the feature-reuse idea from Faster Diffusion. It does not reproduce the original large text-to-image systems.

### Experimental question

Can encoder-feature reuse reduce inference time under a fixed trained checkpoint? The baseline recomputes the encoder every step. The modified sampler reuses cached encoder features at intervals 2 and 4.

### Hypothesis

Interval 2 should provide a useful speedup with a small quality change. Interval 4 should be faster but more likely to introduce visible degradation.

### Reproducibility

The experiment uses a controlled CIFAR-10 split, a compact UNet, 20,000 training steps, 100 sampling steps, matched seeds, and a T4 GPU in the verified run. The complete implementation is in the repository linked in the final report.
"""))

if not any("Optional quantitative quality evaluation" in "".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code"):
    insert_at = next((i for i, c in enumerate(cells) if "# Runtime benchmark" in "".join(c.get("source", []))), len(cells))
    cells.insert(insert_at, markdown("""## Quantitative quality evaluation

The following cell is opt-in because FID requires extra computation and an Inception feature model. It evaluates 1,000 generated images per reuse interval against the CIFAR-10 test split. If the metric is unavailable, report that limitation and use the matched sample grids as qualitative evidence only.
"""))
    cells.insert(insert_at + 1, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": quality_code.splitlines(True)})

path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
print(f"Updated {path} with explanatory markdown and an opt-in quality cell")
