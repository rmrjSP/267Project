from __future__ import annotations

import torch


class GaussianDiffusion:
    def __init__(self, timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02, device: torch.device | None = None):
        self.timesteps = timesteps
        self.device = device or torch.device("cpu")
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def _extract(self, values: torch.Tensor, t: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        return values.gather(0, t).view(t.shape[0], *((1,) * (len(shape) - 1)))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        noise = torch.randn_like(x0) if noise is None else noise
        alpha_bar = self._extract(self.alpha_bars, t, x0.shape)
        return alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise, noise

    @torch.no_grad()
    def sample(self, model, shape: tuple[int, int, int, int], sampling_steps: int, reuse_interval: int = 1, seed: int | None = None):
        generator = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        x = torch.randn(shape, generator=generator, device=self.device)
        schedule = torch.linspace(self.timesteps - 1, 0, sampling_steps, device=self.device).long()
        cache = None
        for step_index, t_value in enumerate(schedule):
            t = torch.full((shape[0],), int(t_value), device=self.device, dtype=torch.long)
            use_cache = cache is not None and reuse_interval > 1 and step_index % reuse_interval != 0
            pred_noise, next_cache = model(x, t, cached_features=cache if use_cache else None)
            cache = next_cache
            alpha_bar = self._extract(self.alpha_bars, t, x.shape)
            x0_pred = (x - (1 - alpha_bar).sqrt() * pred_noise) / alpha_bar.sqrt()
            if step_index == len(schedule) - 1:
                x = x0_pred
            else:
                t_prev = torch.full((shape[0],), int(schedule[step_index + 1]), device=self.device, dtype=torch.long)
                alpha_bar_prev = self._extract(self.alpha_bars, t_prev, x.shape)
                x = alpha_bar_prev.sqrt() * x0_pred + (1 - alpha_bar_prev).sqrt() * pred_noise
        return x.clamp(-1, 1)
