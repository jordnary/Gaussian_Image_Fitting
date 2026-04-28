from __future__ import annotations

import torch

from config import OptimizerConfig, is_teacher
from models import Gaussian2DModel


def _zero_param_group_grads(param_groups: list[dict]) -> None:
    for group in param_groups:
        for param in group["params"]:
            param.grad = None


def build_torch_adam(param_groups: list[dict], lr: float) -> torch.optim.Optimizer:
    torch_groups = [{"params": g["params"], "lr": g["lr"], "base_lr": g["base_lr"]} for g in param_groups]
    return torch.optim.Adam(torch_groups, lr=lr)


class StudentSGD:
    def __init__(self, param_groups: list[dict]) -> None:
        self.param_groups = param_groups

    def zero_grad(self) -> None:
        _zero_param_group_grads(self.param_groups)

    def step(self) -> None:
        with torch.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    param.add_(param.grad, alpha=-lr)


class StudentMomentum:
    def __init__(self, param_groups: list[dict]) -> None:
        self.param_groups = param_groups
        self.velocity: dict[int, torch.Tensor] = {}
        self.momentum = 0.9

    def zero_grad(self) -> None:
        _zero_param_group_grads(self.param_groups)

    def step(self) -> None:
        with torch.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    grad = param.grad
                    state_key = id(param)
                    if state_key not in self.velocity:
                        self.velocity[state_key] = torch.zeros_like(param)
                    velocity = self.velocity[state_key]
                    velocity.mul_(self.momentum).add_(grad)
                    param.add_(velocity, alpha=-lr)


class StudentAdam:
    def __init__(self, param_groups: list[dict]) -> None:
        self.param_groups = param_groups
        self.step_count = 0
        self.state: dict[int, dict[str, torch.Tensor]] = {}
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8

    def zero_grad(self) -> None:
        _zero_param_group_grads(self.param_groups)

    def step(self) -> None:
        self.step_count += 1
        bias_correction1 = 1.0 - self.beta1 ** self.step_count
        bias_correction2 = 1.0 - self.beta2 ** self.step_count

        with torch.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    grad = param.grad
                    state_key = id(param)
                    if state_key not in self.state:
                        self.state[state_key] = {
                            "m": torch.zeros_like(param),
                            "v": torch.zeros_like(param),
                        }
                    state = self.state[state_key]
                    m = state["m"]
                    v = state["v"]
                    m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                    v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)

                    m_hat = m / bias_correction1
                    v_hat = v / bias_correction2
                    param.addcdiv_(m_hat, torch.sqrt(v_hat).add_(self.eps), value=-lr)


class StudentAdamW:
    def __init__(self, param_groups: list[dict]) -> None:
        self.param_groups = param_groups
        self.step_count = 0
        self.state: dict[int, dict[str, torch.Tensor]] = {}
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8
        self.weight_decay = 1e-2

    def zero_grad(self) -> None:
        _zero_param_group_grads(self.param_groups)

    def step(self) -> None:
        self.step_count += 1
        bias_correction1 = 1.0 - self.beta1 ** self.step_count
        bias_correction2 = 1.0 - self.beta2 ** self.step_count

        with torch.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    param.mul_(1.0 - lr * self.weight_decay)

                    grad = param.grad
                    state_key = id(param)
                    if state_key not in self.state:
                        self.state[state_key] = {
                            "m": torch.zeros_like(param),
                            "v": torch.zeros_like(param),
                        }
                    state = self.state[state_key]
                    m = state["m"]
                    v = state["v"]
                    m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                    v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)

                    m_hat = m / bias_correction1
                    v_hat = v / bias_correction2
                    param.addcdiv_(m_hat, torch.sqrt(v_hat).add_(self.eps), value=-lr)


class StudentMuon:
    def __init__(self, param_groups: list[dict]) -> None:
        self.param_groups = param_groups
        self.buffers: dict[int, torch.Tensor] = {}
        self.momentum = 0.95
        self.nesterov = True
        self.ns_steps = 5
        self.eps = 1e-7

    def zero_grad(self) -> None:
        _zero_param_group_grads(self.param_groups)

    def step(self) -> None:
        with torch.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    grad = param.grad
                    state_key = id(param)
                    if state_key not in self.buffers:
                        self.buffers[state_key] = torch.zeros_like(param)
                    buffer = self.buffers[state_key]
                    buffer.mul_(self.momentum).add_(grad)
                    update = grad.add(buffer, alpha=self.momentum) if self.nesterov else buffer
                    update = self._orthogonalize(update)
                    param.add_(update, alpha=-lr)

    def _orthogonalize(self, update: torch.Tensor) -> torch.Tensor:
        if update.ndim < 2:
            return update

        original_shape = update.shape
        matrix = update.reshape(original_shape[0], -1)
        transposed = False
        if matrix.shape[0] < matrix.shape[1]:
            matrix = matrix.t()
            transposed = True

        norm = torch.linalg.matrix_norm(matrix) + self.eps
        x = matrix / norm
        identity = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)

        for _ in range(self.ns_steps):
            xtx = x.t().matmul(x)
            x = 0.5 * x.matmul(3.0 * identity - xtx)

        if transposed:
            x = x.t()
        return x.reshape(original_shape)


def build_optimizer(model: Gaussian2DModel, config: OptimizerConfig):
    name = config.name
    base_lr = config.lr
    param_groups = model.get_param_groups(base_lr, config.param_groups)

    if name == "torch_adam":
        return build_torch_adam(param_groups=param_groups, lr=base_lr)

    if name == "student_sgd":
        if is_teacher():
            from _teacher_solutions.student_optimizers import StudentSGD as TeacherStudentSGD
            return TeacherStudentSGD(param_groups=param_groups)
        return StudentSGD(param_groups=param_groups)

    if name == "student_momentum":
        if is_teacher():
            from _teacher_solutions.student_optimizers import StudentMomentum as TeacherStudentMomentum
            return TeacherStudentMomentum(param_groups=param_groups)
        return StudentMomentum(param_groups=param_groups)

    if name == "student_adam":
        if is_teacher():
            from _teacher_solutions.student_optimizers import StudentAdam as TeacherStudentAdam
            return TeacherStudentAdam(param_groups=param_groups)
        return StudentAdam(param_groups=param_groups)

    if name == "student_adamw":
        if is_teacher():
            from _teacher_solutions.student_optimizers import StudentAdamW as TeacherStudentAdamW
            return TeacherStudentAdamW(param_groups=param_groups)
        return StudentAdamW(param_groups=param_groups)

    if name == "student_muon":
        if is_teacher():
            from _teacher_solutions.student_optimizers import StudentMuon as TeacherStudentMuon
            return TeacherStudentMuon(param_groups=param_groups)
        return StudentMuon(param_groups=param_groups)

    raise ValueError(f"Unknown optimizer name: {name}")
