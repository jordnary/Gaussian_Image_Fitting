from __future__ import annotations

import math

import torch

from config import Config, is_teacher
from models import Gaussian2DModel, inverse_sigmoid, inverse_softplus


class RandomGaussianInitializer:
    def __init__(self, config: Config) -> None:
        self.config = config

    def initialize(self, model: Gaussian2DModel, target_image: torch.Tensor | None = None) -> None:
        del target_image
        num_gaussians = model.num_gaussians
        device = model.center_raw.device

        center_init = torch.rand(num_gaussians, 2, device=device)
        sigma_init = 0.01 + 0.01 * torch.rand(num_gaussians, 1, device=device)
        scale_init = sigma_init.repeat(1, 2)
        rotation_init = torch.zeros(num_gaussians, 2, device=device)
        rotation_init[:, 0] = 1.0
        alpha_value = 0.2 if self.config.model.use_alpha else 1.0
        alpha_init = torch.full((num_gaussians, 1), alpha_value, device=device)
        color_init = 0.5 + 0.3 * torch.randn(num_gaussians, 3, device=device)
        color_init = color_init.clamp(0.05, 0.95)

        model.set_raw_parameters(
            center_raw=inverse_sigmoid(center_init),
            scale_raw=inverse_softplus(scale_init),
            rotation_raw=rotation_init,
            alpha_raw=inverse_sigmoid(alpha_init),
            color_raw=inverse_sigmoid(color_init),
        )


class GridGaussianInitializer:
    def __init__(self, config: Config) -> None:
        self.config = config

    def initialize(self, model: Gaussian2DModel, target_image: torch.Tensor | None = None) -> None:
        del target_image
        num_gaussians = model.num_gaussians
        device = model.center_raw.device

        cols = math.ceil(math.sqrt(num_gaussians))
        rows = math.ceil(num_gaussians / cols)
        xs = (torch.arange(cols, device=device, dtype=torch.float32) + 0.5) / cols
        ys = (torch.arange(rows, device=device, dtype=torch.float32) + 0.5) / rows
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        centers = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)[:num_gaussians]

        cell_size = 1.0 / max(rows, cols)
        scale_value = min(0.025, 0.55 * cell_size)
        scale_init = torch.full((num_gaussians, 2), scale_value, device=device)

        rotation_init = torch.zeros(num_gaussians, 2, device=device)
        rotation_init[:, 0] = 1.0
        alpha_value = 0.15 if self.config.model.use_alpha else 1.0
        alpha_init = torch.full((num_gaussians, 1), alpha_value, device=device)
        color_init = torch.full((num_gaussians, 3), 0.5, device=device)

        model.set_raw_parameters(
            center_raw=inverse_sigmoid(centers),
            scale_raw=inverse_softplus(scale_init),
            rotation_raw=rotation_init,
            alpha_raw=inverse_sigmoid(alpha_init),
            color_raw=inverse_sigmoid(color_init),
        )


class ImageSampleGaussianInitializer:
    def __init__(self, config: Config) -> None:
        self.config = config

    def initialize(self, model: Gaussian2DModel, target_image: torch.Tensor | None = None) -> None:
        if target_image is None:
            RandomGaussianInitializer(self.config).initialize(model, target_image=None)
            return

        num_gaussians = model.num_gaussians
        device = model.center_raw.device
        target = target_image.detach().to(device=device)
        height, width, _ = target.shape

        gray = target.mean(dim=-1).clamp(0.0, 1.0)
        edge = torch.zeros_like(gray)
        edge[:, 1:] += torch.abs(gray[:, 1:] - gray[:, :-1])
        edge[1:, :] += torch.abs(gray[1:, :] - gray[:-1, :])

        colorfulness = torch.std(target.clamp(0.0, 1.0), dim=-1)
        weights = 0.03 + gray + 2.0 * edge + 0.5 * colorfulness
        weights = weights.reshape(-1)
        if not torch.isfinite(weights).all() or weights.sum() <= 0:
            weights = torch.ones(height * width, device=device)

        flat_indices = torch.multinomial(weights, num_gaussians, replacement=True)
        ys = torch.div(flat_indices, width, rounding_mode="floor")
        xs = flat_indices - ys * width

        x_denom = max(width - 1, 1)
        y_denom = max(height - 1, 1)
        jitter_x = (torch.rand(num_gaussians, device=device) - 0.5) / x_denom
        jitter_y = (torch.rand(num_gaussians, device=device) - 0.5) / y_denom
        center_x = xs.to(torch.float32) / x_denom + jitter_x
        center_y = ys.to(torch.float32) / y_denom + jitter_y
        centers = torch.stack([center_x, center_y], dim=-1).clamp(1e-4, 1.0 - 1e-4)

        sampled_colors = target[ys, xs].clamp(0.02, 0.98)

        base_scale = 0.006 + 0.010 * torch.rand(num_gaussians, 1, device=device)
        if self.config.model.use_anisotropic:
            aspect = 0.65 + 0.70 * torch.rand(num_gaussians, 2, device=device)
            scale_init = (base_scale * aspect).clamp(0.004, 0.025)
        else:
            scale_init = base_scale.repeat(1, 2)

        angles = 2.0 * math.pi * torch.rand(num_gaussians, device=device)
        rotation_init = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
        alpha_value = 0.30 if self.config.model.use_alpha else 1.0
        alpha_init = torch.full((num_gaussians, 1), alpha_value, device=device)

        model.set_raw_parameters(
            center_raw=inverse_sigmoid(centers),
            scale_raw=inverse_softplus(scale_init),
            rotation_raw=rotation_init,
            alpha_raw=inverse_sigmoid(alpha_init),
            color_raw=inverse_sigmoid(sampled_colors),
        )


def build_initializer(config: Config):
    name = config.initializer.name

    if name == "random":
        return RandomGaussianInitializer(config)
    if name == "grid":
        if is_teacher():
            from _teacher_solutions.grid_init import GridGaussianInitializer as TeacherGridGaussianInitializer
            return TeacherGridGaussianInitializer(config)
        return GridGaussianInitializer(config)
    if name == "image_sample":
        if is_teacher():
            from _teacher_solutions.image_sample_init import ImageSampleGaussianInitializer as TeacherImageSampleGaussianInitializer
            return TeacherImageSampleGaussianInitializer(config)
        return ImageSampleGaussianInitializer(config)

    raise ValueError(f"Unknown initializer name: {name}")
