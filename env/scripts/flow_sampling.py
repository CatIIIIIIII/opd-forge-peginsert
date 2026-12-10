"""Euler integration of the ForceVLA velocity field in model action space."""

from __future__ import annotations

import torch


def euler_sample(velocity, noise: torch.Tensor, num_steps: int, *, capture_step: int | None = None):
    """Return final actions and, optionally, the selected pre-update (x_t, scalar t)."""
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    if capture_step is not None and not 0 <= capture_step < num_steps:
        raise ValueError("capture_step must index an Euler step")

    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=noise.device)
    t = torch.tensor(1.0, dtype=torch.float32, device=noise.device)
    x_t = noise
    captured = None
    for k in range(num_steps):
        if k == capture_step:
            # Both updates allocate new tensors, so these references retain the visited state.
            captured = (x_t, t)
        v_t = velocity(x_t, t.expand(noise.shape[0]))
        x_t = x_t + dt * v_t
        t = t + dt
    return x_t, captured
