# X-VLA 今晚别当主力：推理快，但在新机械臂上没有成功先例

**结论：今晚的主力方案不建议用 X-VLA。** 主力用 ACT；需要语言条件时，SmolVLA 作为第二选择；X-VLA 只在 ACT 已经跑通、L4 还有空闲时作为可选实验。X-VLA 有两个真实优势。第一，它是 18 个开源 VLA 里边缘推理最快的：Jetson Thor 上 bf16 每次调用 76.7 ms，SmolVLA 是 191 ms。第二，它已原生集成进 LeRobot（`--policy.type=xvla`），有 `action_mode=auto` 可以直接吃 8 维关节动作。但它的预训练动作空间是 EE6D（末端位姿，20 维），而 ElRobot 是 8 电机关节空间控制，社区里"关节空间微调效果差"的报告恰好最多。唯一一个包含 X-VLA 的低成本真机对照评测是 VLA-REPLICA（SO-101，每任务 50 条示教），X-VLA 的分布内成功率是 0.14，低于 SmolVLA 的 0.26 和 ACT 的 0.18。此外，单张 L4 上的训练显存和步速没有任何实测值，只能靠估算。这个 0.9B 模型在论文里刷出了 LIBERO 98.1%，但要在一晚、几十条示教、一个从未见过的 8 维关节臂上复现这种表现，现有证据不支持。好消息是 GPU VM 的驱动是 580.178，满足 LeRobot v0.7.0 要求的 ≥580.65，安装这一项不会卡住。

## 一个 Florence-2 编码器、一串 soft prompt、一个 flow matching 动作头

X-VLA 由清华 AIR 和上海 AI Lab 发布，2025 年 10 月上 arXiv，后被 ICLR 2026 接收，代码 Apache-2.0。**它只有一个尺寸 X-VLA-0.9B**（加载后 0.88B 参数），截至 2026 年 12 月没有 v2 或 1.5 版本（[arXiv](https://arxiv.org/html/2510.10274v1)；[GitHub](https://github.com/2toinf/X-VLA)；[VLA-HWBench](https://arxiv.org/pdf/2610.34717)）。架构分三层。底层是 **Florence-2-Large** 视觉语言编码器：主视角图像和语言指令走完整 VLM，腕部等辅助视角只经过共享视觉骨干。中间是一个 **24 层、hidden 1024、16 头**的普通 Transformer。顶层是 **flow matching** 动作生成，采用最优传输线性路径加 Euler 积分，默认 10 步去噪，一次输出约 30 个动作的 chunk（LeRobot 移植版默认 `chunk_size=32`）（[arXiv](https://arxiv.org/html/2510.10274v1)；[LeRobot docs](https://huggingface.co/docs/lerobot/xvla)）。

"跨机器人"靠的是 **soft prompt**。每个数据源（即每种硬件配置）分配一组 32 个可学习 token，共 30 个 domain 槽位，同时配有该域专属的输入/输出投影。这些 prompt 在网络很早的位置注入，用来吸收相机、硬件和动作空间的差异（[LeRobot docs](https://huggingface.co/docs/lerobot/xvla)）。本质上它和 prefix-tuning 类似：换一台新机器人，就是新学一组 prompt 和投影，骨干网络共享。已占用的 domain ID 包括 Bridge=0、RT1=1、Calvin=2、libero=3 …… AIRBOT=18。

对 ElRobot 来说，**关键是预训练用的动作表示**：绝对末端位置 xyz + Rotate6D 旋转 + 二值夹爪，再补零到 20 维；位置和旋转用 MSE 损失，夹爪用 BCE（[arXiv](https://arxiv.org/html/2510.10274v1)）。预训练数据约 29 万条轨迹，来自 AgiBot、DROID 和 RoboMind，覆盖 7 个平台、5 种机械臂，用 64 张 A100 训练约 4 天（200K iter，batch 1024）（[arXiv appendix](https://arxiv.org/html/2510.10274)）。其中没有 SO-100 一类的低成本舵机臂，也没有关节空间的 8 维单臂。

## 官方成绩很亮眼，独立复现显示它脆弱但推理确实快

论文 Table 2 里，经过逐基准全量微调（batch 128 × 60K 步）的 X-VLA 拿到这些成绩：**LIBERO 平均 98.1**（π0 94.1、OpenVLA-OFT 97.1、SmolVLA 88.8）、**Simpler-WidowX 95.8**（π0 27.8）、RoboTwin-2.0 Easy/Hard 70.0/39.0（π0 46.4/16.4），CALVIN ABC→D 为 4.43，略低于 FLOWER 的 4.53（[arXiv](https://arxiv.org/html/2510.10274v1)）。LoRA 版只训约 9M 参数（约 1%），LIBERO 约 93%、WidowX 54%，与全量微调的 π0 相当。真机部分：双臂 AgileX 叠衣服（Soft-Fold）宣称约 100% 成功、每小时 33 件，但用了 **1,200 条**示教；在预训练里没出现过的 AIRBOT 上，用了 200 条示教（[arXiv appendix](https://arxiv.org/html/2510.10274)）。表中的对比有两个问题。一是表里的 SmolVLA 数字来自其 2.25B 变体，并非社区常用的 0.45B；二是表里没有 π0.5。另外，LeRobot 文档写 `lerobot/xvla-libero` 达到 "93%"，这个数字更像是把 PEFT 结果混了进来，不宜当作该 checkpoint 的实测值（[LeRobot docs](https://huggingface.co/docs/lerobot/xvla)）。

独立评测把官方成绩打了折扣。一篇研究基准方法论的论文复跑 X-VLA：本地 WidowX 堆叠任务只有 **59.7%**；支撑物一改变，降到 31.3%；CALVIN 复跑为 4.165，物块位姿重采样后又掉了 1.03。作者把 95.8% 称作"接近饱和、不能证明能力"的分数，因为用仿真脚本生成的示教就能训到 94.8%（[arXiv 2606.04233](https://arxiv.org/html/2606.04233v1)）。官方 repo 的 issue 里也有类似声音：Dobot Nova2 用户报告同一数据集上 X-VLA "substantially worse" 于 π0；有人用 10 条示教复现 LIBERO-Spatial，只得到 78%，论文宣称约 95%（[X-VLA#100](https://github.com/2toinf/X-VLA/issues/100)）。

推理速度是 X-VLA 被独立证实的强项。VLA-HWBench 在 Jetson AGX Thor 上，用 bf16、2 路 256² 图像、chunk 30，测得 **p50 76.7 ms/次**（每个动作 2.6 ms），是 18 个开源 VLA 里最快的；同条件下 SmolVLA 191 ms，π0.5 405 ms。时间分布上，去噪占 51.7 ms，每步约 4.9 ms。**FP32 下要 646 ms，换成 bf16 快 8.4 倍，动作误差可以忽略**（最大差 0.004）（[VLA-HWBench](https://arxiv.org/pdf/2610.34717)）。在 AMD Ryzen AI Max+ 上则是 206 ms，比 SmolVLA 的 140 ms 慢，说明这个优势依赖硬件。

## LeRobot 集成：命令现成，坑在归一化、相机槽位和关节空间

**版本与安装。** X-VLA 在 **v0.4.3**（PR #2405）进入 LeRobot，policy type 为 `xvla`，安装用 `pip install 'lerobot[xvla]'`。v0.6.1 起改为继承 Transformers 原生的 Florence2。当前版本是 **v0.7.0**，要求 Python 3.12+、transformers 5.22，Linux 上的 torch 使用 CUDA 13 wheel，需要驱动 ≥580.65。**VM 的驱动 580.178 满足要求**，CUDA 12.9 镜像不影响，因为 pip wheel 自带 CUDA runtime。不过 4060 那台机器也要用 `nvidia-smi` 确认驱动，驱动太老就统一钉在 `lerobot[xvla]==0.6.1`。训练和推理必须用同一个 LeRobot 版本，因为 v0.6.1 和 v0.7.0 都改过 processor 和 API（v0.7.0 移除了 `lerobot.async_inference`，`select_action` 可能返回 `PolicyOutput`，`dtype` 成为唯一的精度参数）（[LeRobot releases](https://github.com/huggingface/lerobot/releases)）。

**Checkpoint。** 新机器人从 **`lerobot/xvla-base`** 起步（0.9B，F32 safetensors）。其他 LeRobot 镜像有 `lerobot/xvla-libero`、`-widowx`、`-folding`、`-agibot-world`、`-google-robot`；原版在 `2toINF/X-VLA-Pt` 及 `2toINF/X-VLA-*`，还附带 LoRA adapter。转换成 HF 格式据称会损失约 1%（[lerobot/xvla-base](https://huggingface.co/lerobot/xvla-base)；[GitHub](https://github.com/2toinf/X-VLA)）。这些微调版本都不是单臂关节空间，没有比 base 更贴近 ElRobot 的。

**官方训练命令**（[LeRobot docs](https://huggingface.co/docs/lerobot/xvla)）：

```bash
lerobot-train \
  --dataset.repo_id=YOUR_DATASET \
  --output_dir=./outputs/xvla_training \
  --job_name=xvla_training \
  --policy.path="lerobot/xvla-base" \
  --policy.repo_id="HF_USER/xvla-your-robot" \
  --policy.dtype=bfloat16 \
  --policy.action_mode=auto \
  --steps=20000 \
  --policy.device=cuda \
  --policy.freeze_vision_encoder=false \
  --policy.freeze_language_encoder=false \
  --policy.train_policy_transformer=true \
  --policy.train_soft_prompts=true
```

LeRobot 会自动让 VLM 只用 1/10 学习率，文档称这个比例 "crucial"。`configuration_xvla.py` 的默认值是：lr 1e-4，AdamW betas (0.9, 0.99)，1k warmup，cosine decay 到 30k 步，chunk 32，10 步去噪，`max_action_dim=20`，`max_state_dim=32`，tokenizer `facebook/bart-large`（[configuration_xvla.py](https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/policies/xvla/configuration_xvla.py)）。跑短训练时要设 `--policy.scheduler_decay_steps≈--steps`，否则学习率一直停在峰值附近（[LeRobot HW guide](https://huggingface.co/docs/lerobot/main/hardware_guide)）。

**8 维动作的适配方式。** 用 `action_mode=auto`：从数据集读出真实动作维度 8，补零到 20 维，损失只在前 8 维上算 MSE，输出时再裁回 8 维。夹爪没有任何特殊处理，没有 BCE 也没有 sigmoid，所以对 ST3215 的连续夹爪位置正合适（[action_hub.py](https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/policies/xvla/action_hub.py)）。**千万不要用 `joint` 或 `so101_bimanual` 模式**。前者固定 14 维双臂，夹爪下标 (6,13) 并带 sigmoid；后者有已知 bug，夹爪会被钉在半开位置（[lerobot PR #3411](https://github.com/huggingface/lerobot/issues/3411)）。domain_id 训练时默认是 0，推理时必须设成同一个值。

**最大的坑是归一化。** X-VLA 的 `normalization_mapping` 对图像、state 和 action **全部是 IDENTITY**（[configuration_xvla.py](https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/policies/xvla/configuration_xvla.py)）。官方模型直接在原始的绝对 EE 坐标上训练，靠损失缩放而不是归一化来平衡尺度（[X-VLA#63](https://github.com/2toinf/X-VLA/issues/63)）。如果把 ST3215 的原始 tick（0–4095）直接写进数据集，目标值比预训练尺度大约三个数量级。所以录制器或 Station bridge 里应该先把 tick 转成弧度或 [-1,1] 之类的有界单位，训练和 rollout 用同一套换算。这是推断，没有人验证过。

**已知 issue 汇总。** 用 2 路相机时，训练靠 `--policy.empty_cameras=1` 加 `--rename_map` 能跑通，但 `lerobot-rollout` 会报 "Visual feature mismatch"，修复 PR #4367 还未合并（[lerobot#4245](https://github.com/huggingface/lerobot/issues/4245)）。3 路相机下 saved processor 的 `tokenizer_max_length` 不对，会触发 `Sequence length 1254 exceeds max_len_seq=512`（[lerobot#2655](https://github.com/huggingface/lerobot/issues/2655)）。Hub 上的 processor JSON 缺步骤会导致 rollout 静默失败（[lerobot#3674](https://github.com/huggingface/lerobot/issues/3674)）。在 RTX 5060 Ti + Piper 上，**动作呈阶梯状、机械臂一顿一顿，而同一数据集训练的 ACT 运行平滑并完成了任务**（[lerobot#2942](https://github.com/huggingface/lerobot/issues/2942)）。对 ElRobot 最致命的一类是关节空间微调的失败报告：XLeRobot 17 维关节 LoRA 后"不管挡不挡摄像头都走同一套路线"（[X-VLA#58](https://github.com/2toinf/X-VLA/issues/58)），物体移动后轨迹"每次基本一样"（[X-VLA#76](https://github.com/2toinf/X-VLA/issues/76)），还有用户说 base 在关节数据上微调"did not go well"（[X-VLA#51](https://github.com/2toinf/X-VLA/issues/51)）。135 条示教后，模型会忽略语言里指定的新目标物体（[lerobot#3607](https://github.com/huggingface/lerobot/issues/3607)）。这些报告都不是受控消融，但方向一致：**模型会去拟合一条平均轨迹，不看视觉**。

## L4 上一晚、4060 上实时：算账能过，但全靠估算

**训练显存。** LeRobot 硬件指南把 `xvla` 和 pi0/pi05 一起归为 "Large VLA"：batch 8、AdamW 时峰值显存 **约 24–40 GB**，推荐 A100 40GB+，"24 GB tight at BS 1"。L4 和 4090 属于同一档（[LeRobot HW guide](https://huggingface.co/docs/lerobot/main/hardware_guide)）。"BS 1 就很紧"这句话很可能指 fp32。按 bf16 粗算：权重约 1.8 GB，梯度 1.8 GB，Adam 状态 3.6–7.2 GB，激活之前大约 8–11 GB。因此 1–2 路相机、batch 4–8 在 24 GB 上**有可能**放得下，3 路 640×480 原生分辨率就难说了。显存不够时按这个顺序降：`--batch_size=4` → `--policy.chunk_size=16 --policy.n_action_steps=16` → `--policy.freeze_vision_encoder=true`。v0.7.0 起 `--policy.use_peft=true` 会真的走 LoRA，但没有确认 X-VLA 兼容（[LeRobot releases](https://github.com/huggingface/lerobot/releases)）。

**步数、数据和时间。** 公开数据点很少。官方文档示例用 20k 步，双臂 SO-101 示例用 3k 步。有人用 200 条 episode、batch 16、单卡跑了 20k 步，但没写是什么 GPU（[zuoyerumeng/xvla-m2w-multitask-1gpu](https://huggingface.co/zuoyerumeng/xvla-m2w-multitask-1gpu)）。另一个 SO-101 例子用 193 条、4×A30、10k 步，在疑似仿真的环境里拿到 47/60（[alexhegit card](https://huggingface.co/alexhegit/so101-simstudio-lab01-pnp-xvla-agent193-10k)）。论文在"新机器人"上的最少数据量是 AIRBOT 的 200 条。LIBERO 10 条示教 91.1% 这个结论，适用的是预训练里已有 domain 的情形，不能套到 ElRobot 上。至于单卡 L4 步速，**没有找到任何 X-VLA 实测**。按 0.9B 参数、L4 约为 A100 三分之一的 bf16 吞吐粗估，batch 8 下每步约 0.7–1.5 s，15k 步需要 3–6 小时，一晚能跑完；作为参照，SmolVLA 在 L4 上 batch 4 跑 5 个 epoch 约 3–6 小时（[LeRobot HW guide](https://huggingface.co/docs/lerobot/main/hardware_guide)）。务必先做 50 步冒烟测试，读出 `update_s` 再外推。

**推理显存与延迟。** bf16 权重约 1.8 GB，batch 1 的激活很小，**在 8 GB 的 4060 上放得下**；必须设 `dtype=bfloat16`，FP32 慢 8 倍。4060 上的延迟没有任何公开实测。Thor 上是 77 ms，Jetson AGX Orin 上是 387.5 ms（[VLA-Handbook A17](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md)），4060 估计落在 60–150 ms/chunk 之间。chunk 32 按 30 Hz 执行能覆盖约 1 秒，所以同步执行也只会每秒顿 0.1 s 左右；把去噪步数从 10 降到 5，每少一步约省 5 ms（按 Thor 的数字推算）。**X-VLA 不支持 RTC**，LeRobot 的 RTC 只覆盖 Pi0、Pi0.5、SmolVLA。远程推理服务器虽然把 XVLA 列为"已在真机运行"，但只支持 "chunk only"，而且要求 LeRobot `Robot` 驱动声明 position-hold（[remote_inference README](https://github.com/huggingface/lerobot/blob/main/src/lerobot/remote_inference/README.md)；[LeRobot remote inference docs](https://huggingface.co/docs/lerobot/main/en/remote_inference)）。ElRobot 走的是 Station，这条路一天内接不上。现实可行的做法是在 4060 上自己写循环：`XVLAPolicy.from_pretrained` → `make_pre_post_processors` → `predict_action_chunk`，把输出换算回 tick，经 Station 的 `send_commands` 下发，保留 `--max-delta-ticks` 式的限幅，再用后台线程加简单的 chunk 拼接来缓解卡顿。

## 和 SmolVLA、ACT 正面比：在低成本机械臂上落后

| | ACT | SmolVLA | X-VLA |
|---|---|---|---|
| 参数量 | ~52M | ~450M | 0.9B |
| 训练显存（BS 8, AdamW） | ~2–6 GB | ~10–16 GB | ~24–40 GB（"Large VLA"） |
| 训练时长参考 | 4090 上 5 epoch 约 30–60 min | L4 上 BS 4、5 epoch 约 3–6 h | 单卡 L4 无实测，估计 3–6 h/15k 步 |
| 推理 | 最快，无 VLM | Thor 191 ms/次，支持 RTC | Thor 76.7 ms/次，不支持 RTC，有卡顿报告 |
| 动作空间 | 原生关节 | 原生关节（补齐到 32） | 预训练为 EE6D，关节经 `auto` 补零 |
| VLA-REPLICA SO-101（50 条/任务）ID / OOD | 0.18 / 0.075 | 0.26 / 0.30 | **0.14 / 0.075** |
| Hub 社区规模 | 约 13.7k `act` 标签 | 约 8.6k 个声明的微调 | 约 100 个声明的微调 |

数据来源：[VLA-Handbook](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md)、[LeRobot HW guide](https://huggingface.co/docs/lerobot/main/hardware_guide)、[VLA-HWBench](https://arxiv.org/pdf/2610.34717)、[VLA-REPLICA](https://arxiv.org/html/2605.20774)、[HF models](https://huggingface.co/models?other=base_model:finetune:lerobot/xvla-base)。

VLA-REPLICA 是目前**唯一**一个把 X-VLA 放进去的受控真机评测。设置是 SO-101、10 个任务、每任务 50 条示教、所有模型都训练 40K 步。X-VLA 在分布内和分布外都排在 SmolVLA 后面，在 Stack Block 和 Press Button 两个任务上是 0 分（[VLA-REPLICA](https://arxiv.org/html/2605.20774)）。论文没有说明原因，也没说用的是关节还是 EE 动作，所以不能断定是模型本身差还是集成没做好。不过对一个只有一晚的团队来说，这两种情况的后果一样。其他低成本臂评测都没有纳入 X-VLA，ACT 和 SmolVLA 在其中互有胜负（[ArmnetBench](https://arxiv.org/html/2607.24481v1)；[arXiv 2606.08881](https://arxiv.org/html/2606.08881)）。示教数从 12 增加到 100 时，ACT 的成功率从 1/40 升到 37/40；SmolVLA 在 50 条左右见顶（[arXiv 2610.37170](https://arxiv.org/html/2610.37170)）。也有对 X-VLA 有利的说法：有 Discord 用户称 X-VLA 比 pi0-fast 稳定；LeRobot 的 X-VLA loader 被审计为"干净"，也不受 `compile_model` NaN bug 影响（[VLA-Handbook](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md)）。但这些都是单个用户的说法，抵不过受控评测的结论。我没有找到任何用 X-VLA 的黑客松记录，社区决策树的建议也是"只有 SO-101 → SmolVLA 或 ACT；多机器人 → X-VLA"。

## 结论

X-VLA 的设计初衷是**用大规模、多机器人、EE 空间的数据摊薄每个新 embodiment 的适配成本**。它的优势只在"新机器人和预训练分布足够像，且有几百条示教"时才成立。ElRobot 两条都不满足：8 维舵机关节空间离 EE6D 预训练很远，示教只有几十条。在这种情况下，0.9B 的模型容量和 soft prompt 机制带不来明显先验，剩下的是更长的训练、更多的集成坑（归一化、相机槽位、processor）和"拟合平均轨迹"的风险。它推理快这一点是真的，但 4060 跑 ACT 或 SmolVLA 本来也够快，所以速度不构成选它的理由。

具体建议如下。今晚先把 ACT 训练起来作为 demo 保底，需要按语言切换任务时再训 SmolVLA。L4 有空闲的话，可以把 X-VLA 作为对照实验跑一轮，前提条件有这些：用 `lerobot/xvla-base`、`action_mode=auto`、`dtype=bfloat16`；数据集里的 state/action 先换算成有界单位（不要用原始 tick）；只用 1–2 路相机，名字和数量在训练与推理时完全一致；`scheduler_decay_steps` 和 `steps` 设成相等；先跑 50 步冒烟测试量出显存和步速，再决定 batch 和步数。第二天先在台面上做一个"遮挡摄像头"测试：遮住后机械臂动作不变，就说明它在背轨迹，这时直接换回 ACT。最大的未知是 X-VLA 在 L4 上的真实步速和在 4060 上的真实延迟，目前没有任何公开数字，冒烟测试的结果应记进 `logs/experiments.md`。
