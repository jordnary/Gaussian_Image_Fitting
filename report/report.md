# CM2026 Project 1 实验报告

## 1. 实验设置

本实验使用 1000 个 2D Gaussian 拟合 128 x 128 目标图像。默认消融基线为：

| 配置项 | 设置 |
| --- | --- |
| 目标图像 | `data/real_images/r1_flamingo_128.png` |
| 步数 | 200 |
| Loss | `mse` |
| Initializer | `random` |
| Optimizer | `torch_adam` |
| Scheduler | `constant` |
| Model | `use_anisotropic=True`, `use_alpha=True` |
| Seed | 42 |

本地环境按个人要求使用 Miniconda：

```powershell
cda
conda activate na
python -m pip install -r requirements.txt
```

本地仓库已初始化，并在修改代码前进行了首次提交：`206e76d Initial project state`。

## 2. 实现内容

完成了 `student/` 下四类模块：

| 文件 | 实现内容 |
| --- | --- |
| `student/losses.py` | `l1`, `charbonnier`, `mse_l1`, `mse_edge` |
| `student/initializers.py` | `grid`, `image_sample` |
| `student/optimizers.py` | `student_sgd`, `student_momentum`, `student_adam`, `student_adamw`, `student_muon` |
| `student/schedulers.py` | `cosine`, `warmup_cosine`, `step_decay` |

其中 `student_adam` 使用一阶、二阶矩估计和 bias correction；`student_adamw` 在 Adam 更新前做 decoupled weight decay；`student_muon` 对动量更新做 Newton-Schulz 正交化。所有学生优化器均自行维护参数状态，没有调用 `torch.optim`。

## 3. 任务 1.2 消融实验

所有消融实验均在默认基线基础上每次只改变一个模块，统一汇报最终 `PSNR / MSE / MAE`。

### 3.1 Loss 消融

| Loss | PSNR (dB) | MSE | MAE |
| --- | ---: | ---: | ---: |
| `mse` baseline | 30.7551 | 0.00084040 | 0.01980777 |
| `l1` | 29.7705 | 0.00105427 | 0.01959208 |
| `mse_l1` | 30.4082 | 0.00091029 | 0.01924880 |

`mse` 的最终 PSNR 最好，因为评价指标本身基于 MSE。`l1` 能降低 MAE，但对平方误差不够敏感；`mse_l1` 在 MAE 上略优，但 PSNR 仍低于纯 MSE。

### 3.2 初始化策略消融

| Initializer | PSNR (dB) | MSE | MAE |
| --- | ---: | ---: | ---: |
| `random` baseline | 30.7551 | 0.00084040 | 0.01980777 |
| `grid` | 30.3100 | 0.00093111 | 0.02044583 |
| `image_sample` | 31.8801 | 0.00064862 | 0.01781155 |

`image_sample` 明显提升效果，原因是初始颜色和采样位置已经贴近目标图像，优化器不需要从随机颜色和随机位置开始搜索。`grid` 覆盖更均匀，但初始颜色为中性灰，早期拟合效率不如基线和图像采样。

### 3.3 优化器消融

| Optimizer | PSNR (dB) | MSE | MAE |
| --- | ---: | ---: | ---: |
| `torch_adam` baseline | 30.7551 | 0.00084040 | 0.01980777 |
| `student_sgd` | 10.6774 | 0.08555803 | 0.20468320 |
| `student_momentum` | 11.0516 | 0.07849447 | 0.19698991 |
| `student_adam` | 30.7055 | 0.00085005 | 0.01993301 |
| `student_adamw` | 30.5115 | 0.00088889 | 0.02018918 |
| `student_muon` | 23.2928 | 0.00468511 | 0.04941590 |

`student_adam` 与 `torch_adam` 非常接近，说明实现基本正确。SGD 和 Momentum 表现很差，主要是不同参数组的 raw 参数尺度和梯度尺度差异较大，固定学习率难以同时适配位置、颜色、尺度和透明度。AdamW 的 decoupled weight decay 会轻微压缩 raw 参数，最终略低于 Adam。Muon 对这种 `[N, 2]`、`[N, 3]` 小列维参数矩阵的正交化收益有限。

### 3.4 模型设计消融

| use_anisotropic | use_alpha | PSNR (dB) | MSE | MAE |
| --- | --- | ---: | ---: | ---: |
| False | False | 26.6931 | 0.00214135 | 0.03431939 |
| True | False | 28.2826 | 0.00148503 | 0.02900641 |
| False | True | 27.7498 | 0.00167890 | 0.02693239 |
| True | True baseline | 30.7551 | 0.00084040 | 0.01980777 |

各向异性和 alpha 都有效，并且具有互补性。各向异性提升形状表达能力，alpha 提供强度控制；二者同时开启时，既能拟合拉伸方向，也能控制局部贡献强弱。

### 3.5 学习率调度器消融

| Scheduler | PSNR (dB) | MSE | MAE |
| --- | ---: | ---: | ---: |
| `constant` baseline | 30.7551 | 0.00084040 | 0.01980777 |
| `cosine` | 29.1727 | 0.00120985 | 0.02318128 |
| `warmup_cosine` | 28.5996 | 0.00138050 | 0.02472836 |
| `step_decay` | 29.4816 | 0.00112678 | 0.02244998 |

在本任务中，constant learning rate 最好。原因是训练使用全量图像，没有 minibatch 噪声，且 Adam 已经提供自适应步长；过早衰减学习率会降低后期继续移动 Gaussian 的能力。Warmup 在 200 步短训练中还会损失一部分有效优化步数。

## 4. 任务 2 配置优化

最终采用：

| 配置项 | Task2A / Task2B |
| --- | --- |
| Loss | `mse` |
| Initializer | `image_sample` |
| Optimizer | `student_adam` |
| LR | `5e-2` |
| Scheduler | `constant` |
| Model | `use_anisotropic=True`, `use_alpha=True` |

### 4.1 Task2A: 100 步

| 图像 | PSNR (dB) |
| --- | ---: |
| R1 flamingo | 30.3416 |
| R2 starry night | 27.4911 |
| R3 parkour | 28.7592 |
| S1 night cityscape | 29.8639 |
| S2 mandala | 34.1187 |
| S3 coral reef | 30.4438 |
| 平均 | 30.1697 |

Task2A 平均 PSNR 为 30.1697 dB，高于 29.5 dB 满分阈值。

### 4.2 Task2B: 500 步

| 图像 | PSNR (dB) |
| --- | ---: |
| R1 flamingo | 33.3549 |
| R2 starry night | 29.4089 |
| R3 parkour | 32.5255 |
| S1 night cityscape | 35.9911 |
| S2 mandala | 36.7993 |
| S3 coral reef | 36.0328 |
| 平均 | 34.0187 |

Task2B 平均 PSNR 为 34.0187 dB，高于 33.5 dB 满分阈值。

## 5. 总结

本实验中最有效的设计是 `image_sample` 初始化、Adam 类优化器、各向异性 Gaussian 和 alpha。初始化质量对短步数任务尤其关键；Adam 对不同 raw 参数尺度的适配也很重要。学习率调度器在本任务中不如 constant，说明经典深度学习训练经验不能直接搬到全量图像拟合问题中。

本报告中的数值由本地环境 `na` 实际运行得到。若课程要求披露工具使用，应说明本实验代码整理与报告撰写使用了生成式 AI 辅助，但实验结果来自本地运行。
