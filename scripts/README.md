# 同机启动 Station 和推理

## 终端 1：启动 Station

```bash
cd ~/norma-core/local/station
./station --config ~/embodied-north-star-hackathon/configs/station.yaml --web --tcp
```

## 终端 2：激活环境

```bash
cd ~/embodied-north-star-hackathon
source ~/lerobot/.venv/bin/activate
RUNS=~/lerobot/outputs/train
```

### 选择模型（三选一）

**SmolVLA**（取右侧茶包时把 `left` 改为 `right`）

```bash
POLICY=(--checkpoint "$RUNS/smolvla-left-right-20261203-223705/checkpoints/last/pretrained_model"
        --task "Pick up the tea bag on the left side of the box and place it in the white mug.")
```

**DP，prompt 1（96px 重训版，推荐）**

图像先缩到 96 再裁 84，能用上第三人称相机；训练集动作误差比 224 版低 42%。推理脚本按模型自动把 224 帧缩到 96。

```bash
POLICY=(--checkpoint "$RUNS/dp-prompt-1-96-bs64-20261204-1115/checkpoints/last/pretrained_model")
```

**DP，prompt 1（224 原版）**

```bash
POLICY=(--checkpoint "$RUNS/dp-prompt-1-bs64-20261204-082526/checkpoints/last/pretrained_model")
```

**DP，prompt 2**

```bash
POLICY=(--checkpoint "$RUNS/dp-prompt-2-bs64-20261204-0644/checkpoints/last/pretrained_model")
```

### 启动预览

```bash
SLOTS=(0 1)  # 腕部、第三人称；若预览相反则改为 (1 0)
run_policy() { python scripts/run_remote_policy.py --server localhost:8888 "${POLICY[@]}" --camera-slots "${SLOTS[@]}" "$@"; }
run_policy --preview-image /tmp/station-cameras.jpg && xdg-open /tmp/station-cameras.jpg
```

### 启动单步执行

```bash
run_policy --execute --steps 1
```

### 启动连续执行（Ctrl+C 停止）

```bash
run_policy --execute --steps 0
```

### 使用原始编码器 ticks（采集时的标定范围）

```bash
RAW=(--raw-ticks "$PWD/data/put_tea_bag_into_cup.parquet")
run_policy "${RAW[@]}" --preview-image /tmp/station-cameras.jpg && xdg-open /tmp/station-cameras.jpg
# 确认相机顺序、编码器零点与采集时一致后单步执行
run_policy "${RAW[@]}" --execute --steps 1
```

此模式按相机队列路径排序。先用预览核对腕部和第三人称槽位。
