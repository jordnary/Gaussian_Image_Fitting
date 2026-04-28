from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs_mplcache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(PROJECT_ROOT))

from config import Config
from models import Gaussian2DModel
from renderer import GaussianRenderer
from student.initializers import build_initializer
from student.losses import build_loss
from student.optimizers import build_optimizer
from student.schedulers import build_scheduler
from target_generators import build_target_generator
from train import evaluate_prediction
from utils import resolve_device, set_seed


OUTPUT_ROOT = PROJECT_ROOT / "outputs_report" / "ablation_visuals"
FIGURE_ROOT = PROJECT_ROOT / "report" / "figures"


CASES = [
    {
        "group": "loss",
        "label": "mse",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "loss",
        "label": "l1",
        "loss": "l1",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "loss",
        "label": "mse_l1",
        "loss": "mse_l1",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "initializer",
        "label": "random",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "initializer",
        "label": "grid",
        "loss": "mse",
        "initializer": "grid",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "initializer",
        "label": "image_sample",
        "loss": "mse",
        "initializer": "image_sample",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "optimizer",
        "label": "torch_adam",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "optimizer",
        "label": "student_sgd",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "student_sgd",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "optimizer",
        "label": "student_momentum",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "student_momentum",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "optimizer",
        "label": "student_adam",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "student_adam",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "optimizer",
        "label": "student_adamw",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "student_adamw",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "optimizer",
        "label": "student_muon",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "student_muon",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "model",
        "label": "iso_no_alpha",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": False,
        "alpha": False,
    },
    {
        "group": "model",
        "label": "aniso_no_alpha",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": False,
    },
    {
        "group": "model",
        "label": "iso_alpha",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": False,
        "alpha": True,
    },
    {
        "group": "model",
        "label": "aniso_alpha",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "scheduler",
        "label": "constant",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "constant",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "scheduler",
        "label": "cosine",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "cosine",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "scheduler",
        "label": "warmup_cosine",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "warmup_cosine",
        "anisotropic": True,
        "alpha": True,
    },
    {
        "group": "scheduler",
        "label": "step_decay",
        "loss": "mse",
        "initializer": "random",
        "optimizer": "torch_adam",
        "scheduler": "step_decay",
        "anisotropic": True,
        "alpha": True,
    },
]


def case_key(case: dict) -> tuple:
    return (
        case["loss"],
        case["initializer"],
        case["optimizer"],
        case["scheduler"],
        case["anisotropic"],
        case["alpha"],
    )


def make_config(case: dict) -> Config:
    config = Config()
    config.system.output_dir = "outputs_report/ablation_visuals"
    config.train.num_steps = 200
    config.train.save_video = False
    config.train.save_every = 200
    config.loss.name = case["loss"]
    config.initializer.name = case["initializer"]
    config.optimizer.name = case["optimizer"]
    config.scheduler.name = case["scheduler"]
    config.model.use_anisotropic = case["anisotropic"]
    config.model.use_alpha = case["alpha"]
    return config


def apply_scheduler(optimizer, lr_scale: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * lr_scale


def tensor_to_image(image: torch.Tensor) -> torch.Tensor:
    return image.detach().cpu().clamp(0.0, 1.0)


def run_case(case: dict, device: torch.device) -> dict:
    config = make_config(case)
    set_seed(config.system.seed)

    target = build_target_generator(config).generate(project_root=PROJECT_ROOT, device=device)
    model = Gaussian2DModel(num_gaussians=config.model.num_gaussians).to(device)
    build_initializer(config).initialize(model, target_image=target)
    renderer = GaussianRenderer(
        image_size=config.target.image_size,
        bg_color=config.render.bg_color,
        use_anisotropic=config.model.use_anisotropic,
        use_alpha=config.model.use_alpha,
    )
    optimizer = build_optimizer(model=model, config=config.optimizer)
    scheduler = build_scheduler(config.scheduler)
    loss_fn = build_loss(config.loss)

    losses = []
    with torch.enable_grad():
        for step in range(1, config.train.num_steps + 1):
            apply_scheduler(optimizer, scheduler(step, config.train.num_steps))
            optimizer.zero_grad()
            prediction = renderer.render(model.get_render_params())
            loss = loss_fn(prediction, target)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

    with torch.no_grad():
        prediction = renderer.render(model.get_render_params())
        evaluation = evaluate_prediction(prediction, target)
        error = torch.abs(prediction - target)

    return {
        "case": copy.deepcopy(case),
        "losses": losses,
        "target": tensor_to_image(target),
        "prediction": tensor_to_image(prediction),
        "error": tensor_to_image(error),
        "metrics": {
            "mse": evaluation.mse,
            "mae": evaluation.mae,
            "psnr": evaluation.psnr,
        },
    }


def save_loss_plot(group: str, results: list[dict]) -> Path:
    path = FIGURE_ROOT / f"ablation_{group}_loss.png"
    plt.figure(figsize=(8, 4.6))
    for result in results:
        label = result["case"]["label"]
        plt.plot(result["losses"], linewidth=2, label=label)
    plt.xlabel("Training step")
    plt.ylabel("Optimized loss")
    plt.title(f"{group.capitalize()} ablation: loss curves")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def save_visual_grid(group: str, results: list[dict]) -> Path:
    path = FIGURE_ROOT / f"ablation_{group}_visual.png"
    rows = len(results)
    fig, axes = plt.subplots(rows, 3, figsize=(8.4, 2.6 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)

    for row, result in enumerate(results):
        case = result["case"]
        psnr = result["metrics"]["psnr"]
        images = [result["target"], result["prediction"], result["error"]]
        titles = [
            "Target" if row == 0 else "",
            f"{case['label']} prediction\nPSNR {psnr:.2f} dB",
            "Absolute error",
        ]
        for col, (image, title) in enumerate(zip(images, titles)):
            ax = axes[row, col]
            ax.imshow(image.numpy())
            ax.set_title(title, fontsize=9)
            ax.axis("off")

    fig.suptitle(f"{group.capitalize()} ablation: reconstruction and error maps", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)
    return path


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")

    unique_cases = {}
    for case in CASES:
        unique_cases.setdefault(case_key(case), case)

    result_by_key = {}
    for idx, case in enumerate(unique_cases.values(), start=1):
        print(f"[{idx}/{len(unique_cases)}] {case['group']}::{case['label']}")
        result_by_key[case_key(case)] = run_case(case, device)

    groups: dict[str, list[dict]] = {}
    for case in CASES:
        result = copy.deepcopy(result_by_key[case_key(case)])
        result["case"] = copy.deepcopy(case)
        groups.setdefault(case["group"], []).append(result)

    summary = []
    figure_paths = []
    for group, results in groups.items():
        figure_paths.append(str(save_loss_plot(group, results).relative_to(PROJECT_ROOT)))
        figure_paths.append(str(save_visual_grid(group, results).relative_to(PROJECT_ROOT)))
        for result in results:
            row = copy.deepcopy(result["case"])
            row.update(result["metrics"])
            summary.append(row)

    (OUTPUT_ROOT / "visual_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    (OUTPUT_ROOT / "figures.txt").write_text("\n".join(figure_paths) + "\n", encoding="utf-8")
    print("Generated figures:")
    for figure_path in figure_paths:
        print(f"  {figure_path}")


if __name__ == "__main__":
    main()
