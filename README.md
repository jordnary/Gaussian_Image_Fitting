# Gaussian_Image_Fitting

本仓库是一个 2D Gaussian 图像拟合项目。代码主要围绕可微分渲染流程、自定义数值优化组件和任务配置文件组织，用于将一组二维高斯基元优化成目标图像的近似表示。

## 项目结构

```text
Gaussian_Image_Fitting/
|
|-- config.py
|-- train.py
|-- models.py
|-- renderer.py
|-- target_generators.py
|-- generate_targets.py
|-- utils.py
|-- requirements.txt
|
|-- student/
|   |-- losses.py
|   |-- optimizers.py
|   |-- initializers.py
|   |-- schedulers.py
|
|-- experiments/
|   |-- assignment2_settings.py
|   |-- generate_ablation_visuals.py
|   |-- run_assignment2.py
|
|-- data/
```

## 顶层文件

| 路径 | 说明 |
| --- | --- |
| `config.py` | 定义全局配置，包括目标图像、Gaussian 模型参数、训练选项、loss、optimizer 和 scheduler。 |
| `train.py` | 训练入口文件，负责构建目标图像、初始化 Gaussian 模型并执行优化流程。 |
| `models.py` | 定义 2D Gaussian 模型及其参数约束，包括位置、尺度、旋转、颜色和透明度等。 |
| `renderer.py` | 实现可微分的 2D Gaussian 渲染器，将 Gaussian 参数渲染为图像。 |
| `target_generators.py` | 提供目标图像加载和合成目标生成相关工具。 |
| `generate_targets.py` | 用于生成或准备目标图像的辅助脚本。 |
| `utils.py` | 提供指标计算、可视化、图像保存和训练辅助函数。 |
| `requirements.txt` | 记录项目运行所需的 Python 依赖。 |

## 实现模块

`student/` 目录包含图像拟合流程中的主要自定义数值组件。

| 路径 | 说明 |
| --- | --- |
| `student/losses.py` | 自定义损失函数，用于衡量渲染图像与目标图像之间的差异。 |
| `student/optimizers.py` | 自定义优化器实现，包括 SGD、Momentum、Adam、AdamW 和 Muon 风格的更新方法。 |
| `student/initializers.py` | Gaussian 初始化策略，包括网格初始化和基于图像采样的初始化。 |
| `student/schedulers.py` | 学习率调度器实现，包括 cosine、warmup cosine 和 step decay 等策略。 |

## 实验配置模块

`experiments/` 目录包含预设任务流程所需的配置和运行脚本。

| 路径 | 说明 |
| --- | --- |
| `experiments/assignment2_settings.py` | 保存可编辑的任务配置，用于控制受约束的图像拟合设置。 |
| `experiments/generate_ablation_visuals.py` | 生成消融实验可视化图像，包括 loss 曲线、重建图和绝对误差图。 |
| `experiments/run_assignment2.py` | 根据 `assignment2_settings.py` 中的配置运行预设任务流程。 |

该目录中的脚本代码会进入仓库；脚本运行后生成的图片、指标汇总和缓存文件保存在本地输出目录中，并由 `.gitignore` 忽略。

## 数据目录

| 路径 | 说明 |
| --- | --- |
| `data/` | 存放图像拟合任务使用的图像资源和目标数据。 |

## 代码流程

典型训练流程如下：

1. `config.py` 指定目标图像、模型规模、优化器、损失函数和学习率调度器。
2. `train.py` 通过 `target_generators.py` 加载或生成目标图像。
3. `student/initializers.py` 生成 Gaussian 参数的初始值。
4. `models.py` 保存并约束可学习的 Gaussian 参数。
5. `renderer.py` 将当前 Gaussian 集合渲染为图像。
6. `student/losses.py` 计算重建损失。
7. `student/optimizers.py` 更新 Gaussian 参数。
8. `student/schedulers.py` 在优化过程中调整学习率。
9. `utils.py` 提供指标、可视化和输出相关辅助功能。
