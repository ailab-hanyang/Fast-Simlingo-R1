"""Checkpoint IO shared by training and inference."""

from pathlib import Path

import torch


EXPERT_PREFIX = 'adaptors.driving.action_expert.'
REFERENCE_PREFIX = 'adaptors.driving.grpo.reference.'
LEGACY_PREFIXES = ('adaptors.driving.route_head.', 'adaptors.driving.speed_wps_head.')


def checkpoint_run_dir(checkpoint):
    """Locate the saved Hydra config for a checkpoint file or ZeRO directory."""
    path = Path(checkpoint).resolve(strict=True)
    for parent in (path, *path.parents):
        if (parent / '.hydra' / 'config.yaml').is_file():
            return parent
    raise FileNotFoundError(f'No .hydra/config.yaml found above {path}')


def read_checkpoint(checkpoint):
    """Read a raw state dict, Lightning checkpoint, or DeepSpeed ZeRO checkpoint."""
    path = Path(checkpoint).resolve(strict=True)
    if path.is_dir():
        exported = path / 'pytorch_model.pt'
        if exported.is_file():
            path = exported
        else:
            from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
            return get_fp32_state_dict_from_zero_checkpoint(str(path))
    # Lightning checkpoints may contain saved hyperparameters as well as tensors.
    state = torch.load(path, map_location='cpu', weights_only=False)
    return state['state_dict'] if 'state_dict' in state else state


def load_model_checkpoint(model, checkpoint, *, warm_start=False):
    """Strict inference loading; only training may replace original action heads."""
    state = read_checkpoint(checkpoint)
    driving = model.adaptors.driving
    if warm_start and hasattr(driving, 'grpo'):
        if not any(key.startswith(EXPERT_PREFIX) for key in state):
            raise RuntimeError('GRPO requires a supervised diffusion expert checkpoint')
        if not any(key.startswith(REFERENCE_PREFIX) for key in state):
            # Initialize the fixed reference from the trained SFT expert, not random weights.
            state = dict(state)
            state.update({REFERENCE_PREFIX + key[len(EXPERT_PREFIX):]: value
                          for key, value in list(state.items()) if key.startswith(EXPERT_PREFIX)})
        model.load_state_dict(state, strict=True)
        return
    if (warm_start
            and getattr(model.adaptors.driving, 'use_diffusion', False)
            and not any(key.startswith(EXPERT_PREFIX) for key in state)
            and any(key.startswith(LEGACY_PREFIXES) for key in state)):
        incompatible = model.load_state_dict(state, strict=False)
        expected_missing = {key for key in model.state_dict() if key.startswith(EXPERT_PREFIX)}
        if (set(incompatible.missing_keys) != expected_missing
                or any(not key.startswith(LEGACY_PREFIXES) for key in incompatible.unexpected_keys)):
            raise RuntimeError(f'Incompatible Simlingo warm-start checkpoint: {incompatible}')
    else:
        model.load_state_dict(state, strict=True)
