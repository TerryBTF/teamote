# SmolVLA 和 Diffusion Policy 训练

先编辑 [train.yaml](train.yaml)，把 `common.dataset_root` 改为含有 `meta/info.json` 的 LeRobot v2.1 数据集根目录。共享参数放在 `common`，模型专用参数放在 `smolvla` 或 `dp`。在本目录运行以下命令。

```bash
# SmolVLA 微调，需要 CUDA，首次使用默认基础权重需要访问 Hugging Face。
uv run --with opencv-python-headless python scripts/train.py

# Diffusion Policy 从头训练，自动选择 CUDA 或 CPU。
uv run --with opencv-python-headless python scripts/train_dp.py
```

可通过 `--config /path/to/experiment.yaml` 加载另一份配置。命令行参数优先，例如 `--batch-size 4` 会覆盖 YAML 中的批大小。

两种策略共用数据读取、归一化和统计量模块。OpenCV 用于解码 MP4，图像全部内嵌于 Parquet 时可省略 `--with opencv-python-headless`。最终权重和归一化统计量保存在所选输出目录的 `final/` 下。

训练模块源自 NormaCore 的 smolvla_py，并包含比赛使用的 DP 和 LeRobot v2.1 读取器。上游许可见 [LICENSE.md](LICENSE.md)。
