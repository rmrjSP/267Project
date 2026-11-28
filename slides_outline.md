# Presentation Outline

1. Title — DDPM Feature Reuse for Faster Sampling
2. Motivation — iterative denoising repeatedly evaluates a costly UNet
3. Foundational paper — DDPM forward and reverse processes
4. Recent paper — Faster Diffusion and encoder-feature reuse
5. Research question and hypothesis
6. System design — baseline versus cached encoder features
7. Experimental setup — CIFAR-10, model, seeds, sampling steps, metrics
8. Runtime results — mean runtime and encoder-call reduction
9. Quality results — metric and matched sample grids
10. Ablation — reuse interval 1, 2, and 4
11. Limitations — small model, small dataset, limited compute, simplified adaptation
12. Conclusion — answer the research question and next step
