"""Conditional diffusion over Simlingo's joint route and speed actions."""

import math

import torch
from torch import Tensor, nn


class ActionBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.attn_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, x: Tensor) -> Tensor:
        h = self.attn_norm(x)
        x = x + self.attention(h, h, h, need_weights=False)[0]
        return x + self.ff(self.ff_norm(x))


class DiffusionActionExpert(nn.Module):
    """Velocity-prediction diffusion with a cosine schedule and DDIM sampling.

    Each noisy action token is conditioned on its corresponding contextualized
    VLM query. Bidirectional attention couples the route and speed horizons.
    """

    def __init__(self, hidden_size: int, num_actions: int, width: int = 256, steps: int = 10):
        super().__init__()
        if steps < 1:
            raise ValueError("Diffusion sampling requires at least one step")
        self.steps = steps
        self.context_proj = nn.Linear(hidden_size, width)
        self.action_proj = nn.Linear(2, width)
        self.time_proj = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        self.position = nn.Parameter(torch.randn(1, num_actions, width) * 0.02)
        self.blocks = nn.Sequential(ActionBlock(width), ActionBlock(width))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    @staticmethod
    def coefficients(t: Tensor):
        # Keep schedule and solver arithmetic in float32, including mixed precision.
        angle = t.float() * (math.pi / 2)
        return angle.cos()[:, None, None], angle.sin()[:, None, None]

    def forward(self, features: Tensor, noisy_actions: Tensor, t: Tensor) -> Tensor:
        dtype = self.action_proj.weight.dtype
        alpha, sigma = self.coefficients(t)
        time = torch.cat((alpha, sigma), dim=-1).to(dtype)
        h = (self.context_proj(features.to(dtype)) + self.action_proj(noisy_actions.to(dtype))
             + self.time_proj(time) + self.position)
        return self.output(self.blocks(h)).float()

    def training_loss(self, features: Tensor, actions: Tensor, mask: Tensor):
        """Return elementwise diffusion loss and the estimated clean actions."""
        actions = actions.float() * mask
        noise = torch.randn_like(actions) * mask
        t = torch.rand(actions.size(0), device=actions.device, dtype=torch.float32)
        alpha, sigma = self.coefficients(t)
        noisy = alpha * actions + sigma * noise
        target_velocity = alpha * noise - sigma * actions
        velocity = self(features, noisy, t) * mask
        loss = (velocity - target_velocity).square()
        clean = alpha * noisy - sigma * velocity
        return loss, clean

    @torch.no_grad()
    def sample(self, features: Tensor, mask: Tensor) -> Tensor:
        batch, tokens, _ = features.shape
        actions = torch.randn(batch, tokens, 2, device=features.device, dtype=torch.float32) * mask
        times = torch.linspace(1, 0, self.steps + 1, device=features.device, dtype=torch.float32)
        for i in range(self.steps):
            t = times[i].expand(batch)
            next_t = times[i + 1].expand(batch)
            alpha, sigma = self.coefficients(t)
            next_alpha, next_sigma = self.coefficients(next_t)
            velocity = self(features, actions, t) * mask
            clean = alpha * actions - sigma * velocity
            noise = sigma * actions + alpha * velocity
            actions = next_alpha * clean + next_sigma * noise
        return actions * mask
