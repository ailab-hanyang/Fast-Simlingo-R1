"""Offline group-relative policy optimization for diffusion action trajectories."""

import copy
import math

import torch
from torch import Tensor, nn


def group_advantages(rewards: Tensor) -> Tensor:
    """Normalize only across samples generated from the same driving context."""
    return (rewards - rewards.mean(dim=1, keepdim=True)) / (rewards.std(dim=1, unbiased=False, keepdim=True) + 1e-6)


def trajectory_rewards(predictions, labels):
    """Negative ADE + half FDE in meters, averaged across action streams."""
    scores = []
    for name, prediction in predictions.items():
        errors = (prediction - labels[name]).norm(dim=-1)
        scores.append(-(errors.mean(dim=-1) + 0.5 * errors[..., -1]))
    return torch.stack(scores, dim=-1).mean(dim=-1)


def gaussian_log_prob(value, mean, std, mask):
    log_prob = -0.5 * ((value - mean) / std).square() - std.log() - 0.5 * math.log(2 * math.pi)
    return (log_prob * mask).sum(dim=(-1, -2))


class DiffusionGRPO(nn.Module):
    """One on-policy GRPO update per group of stochastic diffusion rollouts.

    Each reverse transition is a Gaussian policy action. The terminal trajectory
    reward is shared across its denoising steps; a frozen SFT expert provides
    the reference KL. Inference continues to use the original deterministic DDIM.
    """

    def __init__(self, expert, group_size=4, eta=0.5, min_std=0.05, clip_eps=0.2, kl_beta=0.01):
        super().__init__()
        if group_size < 2 or not 0 < eta <= 1 or not 0 < min_std < 1:
            raise ValueError('GRPO requires group_size >= 2, 0 < eta <= 1 and 0 < min_std < 1')
        if not 0 < clip_eps < 1 or kl_beta < 0:
            raise ValueError('Invalid GRPO clipping or KL coefficient')
        self.reference = copy.deepcopy(expert).requires_grad_(False)
        self.group_size = group_size
        self.eta = eta
        self.min_std = min_std
        self.clip_eps = clip_eps
        self.kl_beta = kl_beta

    def transition(self, expert, features, state, t, next_t, mask):
        alpha, sigma = expert.coefficients(t)
        next_alpha, next_sigma = expert.coefficients(next_t)
        velocity = expert(features, state, t) * mask
        clean = alpha * state - sigma * velocity
        noise = sigma * state + alpha * velocity
        # Stochastic DDIM variance, with a floor so even the terminal transition
        # has a valid likelihood and policy gradient.
        variance = (next_sigma.square() / sigma.square().clamp_min(1e-8)) * (
            1 - alpha.square() / next_alpha.square().clamp_min(1e-8)
        ).clamp_min(0)
        std = (self.eta * variance.sqrt()).clamp_min(self.min_std)
        direction = (next_sigma.square() - std.square()).clamp_min(0).sqrt()
        mean = (next_alpha * clean + direction * noise) * mask
        return mean, std

    @torch.no_grad()
    def rollout(self, expert, features, mask):
        batch, tokens, _ = features.shape
        state = torch.randn(batch, tokens, 2, device=features.device, dtype=torch.float32) * mask
        times = torch.linspace(1, 0, expert.steps + 1, device=features.device, dtype=torch.float32)
        states = [state]
        log_probs = []
        for i in range(expert.steps):
            t, next_t = times[i].expand(batch), times[i + 1].expand(batch)
            mean, std = self.transition(expert, features, state, t, next_t, mask)
            state = (mean + std * torch.randn_like(state)) * mask
            states.append(state)
            log_probs.append(gaussian_log_prob(state, mean, std, mask))
        return states, torch.stack(log_probs, dim=1), times

    def forward(self, expert, features, mask, decode_actions, labels):
        # The VLM is fixed during this stage, so policy and reference share context.
        batch = features.size(0)
        features = features.detach().repeat_interleave(self.group_size, dim=0)
        with torch.no_grad():
            states, old_log_probs, times = self.rollout(expert, features, mask)
            predictions = decode_actions(states[-1])
            expanded_labels = {name: value.repeat_interleave(self.group_size, dim=0).float()
                               for name, value in labels.items()}
            rewards = trajectory_rewards(predictions, expanded_labels).reshape(batch, self.group_size)
            advantages = group_advantages(rewards).flatten()

        policy_losses, kls, ratios = [], [], []
        for i in range(expert.steps):
            t, next_t = times[i].expand(features.size(0)), times[i + 1].expand(features.size(0))
            mean, std = self.transition(expert, features, states[i], t, next_t, mask)
            log_prob = gaussian_log_prob(states[i + 1], mean, std, mask)
            ratio = (log_prob - old_log_probs[:, i]).clamp(-20, 20).exp()
            clipped = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
            policy_losses.append(-torch.minimum(ratio * advantages, clipped * advantages))
            ratios.append(ratio.detach())

            with torch.no_grad():
                ref_mean, _ = self.transition(self.reference, features, states[i], t, next_t, mask)
            # Exact KL for Gaussians with the same fixed transition variance.
            kls.append((0.5 * ((mean - ref_mean) / std).square() * mask).sum(dim=(-1, -2)))

        policy_loss = torch.stack(policy_losses, dim=1).mean()
        kl = torch.stack(kls, dim=1).mean()
        return policy_loss + self.kl_beta * kl, {
            'policy_loss': policy_loss.detach(),
            'kl': kl.detach(),
            'reward': rewards.mean(),
            'reward_std': rewards.std(dim=1, unbiased=False).mean(),
            'ratio': torch.stack(ratios).mean(),
        }
