<div align="center">

# π0.5 · LIBERO 复现

**从公开权重出发，完成训练、评测，并查看真实仿真 rollout。**

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Benchmark](https://img.shields.io/badge/Benchmark-LIBERO-0d9488)](docs/results.md)
[![Variant](https://img.shields.io/badge/LIBERO--Plus-evaluation_entry-6366f1)](docs/benchmarks.md)

[快速开始](#快速开始) · [实测结果](#实测结果) · [演示](#真实-rollout-展示) · [变体评测](docs/benchmarks.md) · [完整指南](docs/setup.md)

![项目概览：复现、微调、变体评测与真实演示](docs/figures/overview.svg)

</div>

本仓库记录 Physical Intelligence **pi0.5** 在 **LIBERO** 上的复现与全量微调，
提供可复用的评测工具，并扩展 **LIBERO-Plus** 鲁棒性评测入口。
公开流程使用可配置路径，不依赖作者的服务器、账号或缓存目录。

- **复现证据**：官方 checkpoint、自行微调结果、CSV 与训练图表。
- **通用评测**：任务筛选、逐 episode 结果、运行元数据及可选视频。
- **鲁棒性扩展**：独立的 LIBERO-Plus 环境、扰动类别汇总与实验性训练数据配置。

> **当前状态**：原版 LIBERO 的数字来自已完成的历史实验。
> LIBERO-Plus 已实现接口与协议测试，**尚未完成本仓库的仿真 benchmark**。
> 仓库不附带自行微调的模型权重和完整原始日志。

## 真实 rollout 展示

以下视频来自 **官方 pi05_libero checkpoint** 的历史评测，任务相同：
“拿起木柜上的黑碗并放到盘子上”。成功与失败片段经过选取，用于展示行为，不能代表总体成功率。

| 成功案例 | 失败案例 |
|:---:|:---:|
| ![成功放置黑碗](docs/demos/libero_spatial_success.gif) | ![未成功完成放置](docs/demos/libero_spatial_failure.gif) |
| [完整 MP4](docs/demos/libero_spatial_success.mp4) | [完整 MP4](docs/demos/libero_spatial_failure.mp4) |

[视频来源与重新生成](docs/demos/README.md) · [来源记录 JSON](docs/demos/provenance.json)

## 实测结果

| 原版 LIBERO 评测 | Spatial | Object | Goal | LIBERO-10 | 平均 |
|---|---:|---:|---:|---:|---:|
| 官方 pi0.5 checkpoint 独立复现 | 98.2% | 98.8% | 96.8% | 92.6% | **96.60%** |
| pi05_base → LIBERO 全量微调 | 98.4% | 98.4% | 96.8% | 91.8% | **96.35%** |

每行均为：**10 个任务/suite × 50 次/任务 × 4 个 suite = 2,000 episodes**，
客户端 seed 为 7。微调配置：**2×A800-80GB、全局 batch 64、30,000 steps，
约 28.4 小时**（含最终保存）。这些是使用上游客户端的独立评测，不能直接作为配对优越性结论，
也不意味着运行本项目必须使用该硬件。

![成功率比较及置信区间](docs/figures/libero_sr_comparison.png)

[完整结果与局限](docs/results.md) · [方法与协议](docs/method.md) · [历史环境](docs/env_snapshot.md)

## 快速开始

**前提**：Linux、[uv](https://docs.astral.sh/uv/)、策略服务所需 GPU/驱动，
以及支持无界面仿真的 EGL 环境。请先按照 [安装指南](docs/setup.md) 分别安装
固定版本的 openpi 环境与独立模拟器环境。克隆时初始化子模块：

```bash
git clone --recurse-submodules https://github.com/Jinfeng50/openpi-libero-reproduction.git
cd openpi-libero-reproduction
source scripts/env.sh
```

安装完成后，在终端 1 启动策略服务：

```bash
cd "$OPENPI_DIR"
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_libero
```

在终端 2，从仓库根目录运行 **一个任务、一次 episode**：

```bash
source scripts/env.sh
./scripts/eval.sh --task-suite-name libero_spatial --task-ids 0 \
  --num-trials-per-task 1 --output-dir experiments/smoke \
  --checkpoint-id gs://openpi-assets/checkpoints/pi05_libero
```

输出保存在 `experiments/smoke/`：`episodes.csv`、`metadata.json`、`summary.json`
及 `videos/`。首次启动服务可能需要下载权重和 JAX 编译。
单次 smoke test 用于检查链路，不等于复现完整结果。

| 你的目标 | 对应入口 |
|---|---|
| 不训练，直接评测公开权重 | [安装与完整评测](docs/setup.md) |
| 在原版 LIBERO 上微调 pi05_base | [训练流程](docs/setup.md#5-full-fine-tuning) |
| 测试 LIBERO-Plus 鲁棒性 | [变体安装与评测](docs/benchmarks.md) |
| 理解数据与归一化 | [数据说明](docs/data.md) |
| 研究独立的 latent critic | [研究记录与负结果](docs/world_model_direction.md) |

## Benchmark 覆盖范围

| Benchmark | 当前入口 | 结果状态 |
|---|---|---|
| LIBERO Spatial / Object / Goal / 10 | 训练流程与评测 | 已有历史结果 |
| LIBERO-90 | 评测入口 | 尚未评测 |
| LIBERO-Plus | 评测与实验性训练数据配置 | 尚未评测 |

LIBERO-Plus 使用扩展任务集与 **每任务一次评测**，不能沿用原版每任务 50 次的配置。
[变体指南](docs/benchmarks.md) 分别提供评测 assets 和训练数据集链接。
已提供适配其公开 LeRobot 字段的实验性训练配置，但尚未完成实际训练验证；切换评测参数不会自动切换训练数据。

## 仓库结构

```text
scripts/env.sh             通用路径与环境变量
scripts/eval_libero.py     原版 / Plus 评测与逐 episode 记录
scripts/run_full_pipeline.sh  归一化 → 训练 → 服务 → 评测
scripts/plot_results.py    CSV → 结果图（PNG + SVG）
scripts/make_demo.py       真实 rollout MP4 → GIF
src/openpi_libero_reproduction/  协议、transition 与可选 critic 工具
tests/                     CPU 测试
experiments/               精简实验结果 CSV
docs/                      安装、协议、图表与演示
third_party/               固定版本的 openpi 和 LIBERO 子模块
```

## 测试与贡献

安装评测环境后运行：

```bash
source scripts/env.sh
"$EVAL_PYTHON" -m unittest discover -s tests -v
"$EVAL_PYTHON" scripts/eval_libero.py --help
```

在绘图使用的 Python 环境安装 `matplotlib` 后，运行 `python scripts/plot_results.py`
即可从 CSV 重新生成图表。欢迎提交实测硬件配置、附带元数据的变体结果与可复现的问题报告。
详见 [贡献说明](CONTRIBUTING.md) 和 [故障排查](docs/troubleshooting.md)。

## 致谢与许可

基于 [openpi](https://github.com/Physical-Intelligence/openpi)、
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 和
[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus)。本仓库是独立复现项目，
不是上述团队的官方发布。使用时请引用原始模型与 benchmark。

仓库工具代码采用 [Apache-2.0](LICENSE)。上游代码、权重和数据资产遵循各自许可。
图表、CSV 与精选仿真视频用于记录实验，不包含模型权重分发。
