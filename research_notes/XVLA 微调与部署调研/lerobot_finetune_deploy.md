# X-VLA fine-tuning and deployment via LeRobot: practical details for ElRobot (8-dim joints, 1x L4 train, RTX 4060 infer)

Research date 2026-12-03. Primary sources are the LeRobot docs and source, the LeRobot release notes, HF model cards and the official X-VLA repo. Everything marked **[ESTIMATE]** or **[INFERENCE]** is my own reasoning and is not documented.

## Q1: LeRobot version, policy type, docs, extras, breaking changes

### Takeaway
X-VLA came into LeRobot in **v0.4.3** as `--policy.type=xvla`, and you install it with `pip install 'lerobot[xvla]'`. The current release is **v0.7.0 (05 Nov)**, which needs Python 3.12+, transformers 5.x, CUDA-13 torch wheels (NVIDIA driver ≥ 580.65), and the new `lerobot-rollout` / `lerobot-policy-server` inference stack. The old `lerobot.async_inference` was removed.

### Cited Findings
- "feat(policies): Add X-VLA" by @jadechoghari (#2405) shipped in **v0.4.3 (22 Jan)**. The follow-ups were "Docs: Update X-VLA training strategies/commands" (#2611) and "docs: add auto in docs for xvla" (#2645). — [LeRobot releases](https://github.com/huggingface/lerobot/releases)
- Policy type string: `policy.type=xvla`. Docs page: huggingface.co/docs/lerobot/xvla. Install: `pip install -e ".[xvla]"` from source, or `pip install 'lerobot[xvla]'` from PyPI. — [LeRobot X-VLA docs](https://huggingface.co/docs/lerobot/xvla)
- v0.5.0 (09 Mar): Python 3.12+ became the minimum and LeRobot moved to Transformers v5. — [LeRobot releases](https://github.com/huggingface/lerobot/releases)
- v0.6.0 (06 Jul): minimum PyTorch 2.7, transformers bumped to 5.4.0, X-VLA doc links fixed (#3291), LoRA resume-from-Hub fixed. — [LeRobot releases](https://github.com/huggingface/lerobot/releases)
- v0.6.1 (03 Aug): X-VLA was refactored to "subclass native Transformers Florence2 instead of vendoring it" (#4089), and `lerobot.types` was renamed to `lerobot.lerobot_types`. — [LeRobot releases](https://github.com/huggingface/lerobot/releases)
- v0.7.0 (05 Nov) breaking changes:
  - Linux torch/torchvision now come from PyPI as **CUDA 13 builds, which need NVIDIA driver ≥ 580.65**. transformers is pinned to 5.22.
  - `lerobot.async_inference` and `lerobot[async]` were removed. Use `lerobot[remote]`, `lerobot-policy-server` and `lerobot-rollout --inference.type=remote` instead.
  - "`--policy.use_peft=true` alone now trains LoRA instead of silently fully fine-tuning".
  - `select_action` / `predict_action_chunk` may return a `PolicyOutput` instead of a tensor.
  - `dtype` is now the only precision key (`torch_dtype` / `vlm_dtype` were removed).
  - `lerobot.rollout.inference` became `lerobot.inference`.

  — [LeRobot releases](https://github.com/huggingface/lerobot/releases)
- A community X-VLA model trained with `lerobot[dataset,training,xvla]==0.6.0` shows that 0.6.x is known to work end to end. — [zuoyerumeng/xvla-m2w-multitask-1gpu](https://huggingface.co/zuoyerumeng/xvla-m2w-multitask-1gpu)

### Inferences
- **[INFERENCE]** Check `nvidia-smi` for the driver version on both the L4 box and the 4060 laptop before installing v0.7.0. If the driver is older than 580.65, either pin `lerobot[xvla]==0.6.1` (or 0.6.0) or install torch from a CUDA-12 index. This is the most likely install-night blocker.
- **[INFERENCE]** Use the same LeRobot version for training and inference. The v0.6.1 Florence2 refactor and the v0.7.0 processor/API changes mean that checkpoints and processors saved by one version may not load cleanly in another.

### Gaps
- I found no X-VLA-specific entry in the v0.7.0 notes. The release-page lists were truncated, so smaller X-VLA fixes may exist that I could not see.

## Q2: Pretrained checkpoints and which one to start from

### Takeaway
For a new arm, start from **`lerobot/xvla-base`**: 0.9B params, F32 safetensors, Apache-2.0. The LeRobot fine-tuned variants are `lerobot/xvla-libero`, `-widowx`, `-folding`, `-agibot-world` and `-google-robot`. The original repo publishes the same models under `2toINF/X-VLA-*`, including LoRA adapters.

### Cited Findings
- LeRobot checkpoints:
  - `lerobot/xvla-base`: 0.9B. Phase I pretraining on 290K episodes from Droid, Robomind and Agibot, covering seven platforms and five arm types.
  - `lerobot/xvla-libero`: 93% on LIBERO.
  - `lerobot/xvla-widowx`: BridgeData.
  - `lerobot/xvla-folding`: Soft-FOLD cloth folding.
  - `lerobot/xvla-agibot-world`: AgileX.
  - `lerobot/xvla-google-robot`.

  — [LeRobot X-VLA docs](https://huggingface.co/docs/lerobot/xvla)
- `lerobot/xvla-base` model card: 0.9B params, tensor type F32, safetensors, Apache-2.0. Its suggested command uses `--policy.dtype=bfloat16 --steps=100000 --batch_size=4` and lists `gradient_checkpointing` as an optional policy flag. — [lerobot/xvla-base](https://huggingface.co/lerobot/xvla-base)
- The original repo's checkpoints:
  - Foundation model: `2toINF/X-VLA-Pt`.
  - Full fine-tunes: `X-VLA-AgiWorld-Challenge`, `X-VLA-Calvin-ABC_D`, `X-VLA-Google-Robot`, `X-VLA-Libero` (98.1%), `X-VLA-VLABench`, `X-VLA-RoboTwin2`, `X-VLA-WidowX`, `X-VLA-SoftFold`.
  - LoRA adapters: `X-VLA-libero-{spatial,object,goal,long}-peft` and `X-VLA-simpler-widowx-peft`.

  The repo also says converting to HF format costs about 1% in performance. — [2toINF/X-VLA GitHub](https://github.com/2toINF/X-VLA)

### Inferences
- **[ESTIMATE]** 0.9B params in F32 comes to about 3.6 GB on disk, or about 1.8 GB of weights when loaded in bf16.
- **[INFERENCE]** None of the fine-tuned checkpoints uses a joint-space single arm close to ElRobot. `xvla-base` is the right starting point, because the task-specific variants add priors for other embodiments and action spaces.

### Gaps
- Exact file size of `lerobot/xvla-base` was not shown on the card.

## Q3: Training command and key hyperparameters

### Takeaway
The official LeRobot recipe is `lerobot-train --policy.path=lerobot/xvla-base --policy.dtype=bfloat16 --policy.action_mode=auto` with every component trainable. LeRobot applies 1/10 of the learning rate to the VLM automatically. The defaults are lr 1e-4, AdamW betas (0.9, 0.99), 1k warmup, cosine decay over 30k steps, chunk 32 and 10 denoising steps. The docs examples use 3k to 20k steps.

### Cited Findings
- Recommended command from the docs, quoted exactly:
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
  The docs say: "we recommend not freezing the VLM, and also setting the `policy.dtype=bfloat16` to not hit OOM errors". The bimanual SO101 example uses `--steps=3000 --policy.action_mode=so101_bimanual`. — [LeRobot X-VLA docs](https://huggingface.co/docs/lerobot/xvla)
- "the Vision-Language Model (VLM) must be trained with only 1/10 of the base learning rate, while all other components use the full LR … This is already done for you by default." The docs add that matching the official numbers "may require an additional warm-up LR schedule for soft-prompts". — [LeRobot X-VLA docs](https://huggingface.co/docs/lerobot/xvla)
- Config defaults in `configuration_xvla.py`:

  | Group | Defaults |
  |---|---|
  | Chunking | `n_obs_steps=1`, `chunk_size=32`, `n_action_steps=32` |
  | Precision | `dtype=float32`, can be set to bfloat16 |
  | Normalization | `normalization_mapping` is **IDENTITY for visual, state and action** |
  | Language | tokenizer `facebook/bart-large`, max length 64 |
  | Transformer head | `hidden_size=1024`, `depth=24`, `num_heads=16`, `num_domains=30`, `len_soft_prompts=32` |
  | Action and state | `action_mode="ee6d"`, `num_denoising_steps=10`, `use_proprio=True`, `max_state_dim=32`, `max_action_dim=20` |
  | Images | `resize_imgs_with_padding=None` (empty cameras fall back to 480x640), `num_image_views=None` (derived from the data), `empty_cameras=0` |
  | Freezing | all four freeze/train flags default to "train everything" |
  | Optimizer | `optimizer_lr=1e-4`, `betas=(0.9, 0.99)`, `eps=1e-8`, `weight_decay=0.0`, `grad_clip_norm=10.0`, `soft_prompt_lr_scale=1.0`, `soft_prompt_warmup_lr_scale=None` |
  | Scheduler | `warmup_steps=1000`, `decay_steps=30000`, `decay_lr=2.5e-6`, cosine with warmup |

  The source has no gradient-checkpointing field and no LoRA field. — [configuration_xvla.py](https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/policies/xvla/configuration_xvla.py)
- On shorter runs, the hardware guide says to set `--policy.scheduler_decay_steps≈--steps`, "Otherwise the LR stays near its peak and never decays." — [LeRobot HW guide](https://huggingface.co/docs/lerobot/main/hardware_guide)
- The docs' OOM advice is to reduce `chunk_size` (for example 32 to 16), enable gradient checkpointing, reduce batch size, and freeze more components. — [LeRobot X-VLA docs](https://huggingface.co/docs/lerobot/xvla)
- Multi-camera settings: `policy.num_image_views=3`, and `policy.empty_cameras=1` adds a zero-padded view. — [LeRobot X-VLA docs](https://huggingface.co/docs/lerobot/xvla)
- LoRA in LeRobot: from v0.7.0, "`--policy.use_peft=true` alone now trains LoRA". — [LeRobot releases](https://github.com/huggingface/lerobot/releases)
- Community single-GPU run: batch 16, 20k steps, lr 1e-4, 1k warmup, bf16, 3 cameras, 200 episodes / 120k frames, final eval_loss 0.018. The GPU model is not stated. — [zuoyerumeng/xvla-m2w-multitask-1gpu](https://huggingface.co/zuoyerumeng/xvla-m2w-multitask-1gpu)

### Inferences
- **[INFERENCE]** Draft overnight command for ElRobot on an L4. It has not been run.
  ```bash
  lerobot-train --dataset.repo_id=<team>/elrobot_<task> --policy.path=lerobot/xvla-base \
    --policy.repo_id=<team>/xvla-elrobot --policy.dtype=bfloat16 --policy.action_mode=auto \
    --policy.max_action_dim=20 --policy.device=cuda --batch_size=8 --steps=15000 \
    --policy.scheduler_decay_steps=15000 --save_freq=2500 \
    --output_dir=outputs/xvla_elrobot --job_name=xvla_elrobot
  ```
  If it runs out of memory, drop to `--batch_size=4`, then `--policy.chunk_size=16 --policy.n_action_steps=16`, then `--policy.freeze_vision_encoder=true`.
- **[INFERENCE]** Do a 50-step smoke run first. It checks loading, memory and the step time before you commit the night.
- **[INFERENCE]** `--policy.use_peft=true` is a generic LeRobot flag in v0.7.0. I did not confirm that the X-VLA policy works with it, so test it before relying on it.

### Gaps
- I found no documented default input image resolution for the LeRobot X-VLA port. `resize_imgs_with_padding` defaults to None, so images may go in at native size, which affects both memory and speed. The VLA-HWBench measurements used 256x256 images.
- The xvla-base model card lists a gradient-checkpointing flag, but the config source shows none. The CLI name is unverified.

## Q4: Adapting to a new 8-dim joint embodiment

### Takeaway
Use `action_mode=auto`. It zero-pads the 8-dim action to the model's 20 dims, computes MSE only on the 8 real dims, and trims the output back to 8. It gives the gripper **no** special treatment: no BCE loss and no sigmoid. State is padded to `max_state_dim=32`. Domain ID defaults to 0 for training, and you must use the same ID at inference.

The biggest trap is that X-VLA's normalization is **IDENTITY** for state and action. Raw ST3215 ticks (0–4095) go into the model unscaled unless you convert them yourself.

### Cited Findings
- `auto` mode, per the docs:
  - "Reads `action_feature.shape[-1]` from your dataset."
  - "Model outputs `max_action_dim` (default 20)."
  - "Loss is computed only on the real dimensions: `MSE(pred[:,:,:real_dim], target[:,:,:real_dim])`."
  - "Postprocess trims output back to `real_dim`."
  - The docs recommend it for new robots.

  — [LeRobot X-VLA docs](https://huggingface.co/docs/lerobot/xvla)
- `AutoActionSpace` source: MSE only, no `gripper_idx`, proprio returned unchanged, action zero-padded from real_dim to max_dim, and no sigmoid in postprocess. By contrast, `joint` mode is fixed at 14 dims with grippers at (6, 13), BCE at 0.1 weight and a sigmoid output, which makes it bimanual-specific. The registered modes are `ee6d`, `joint`, `agibot_ee6d`, `franka_joint7`, `auto` and `so101_bimanual`. — [action_hub.py](https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/policies/xvla/action_hub.py)
- Domain IDs: "During Training: By default, domain_id is set to 0." "During Evaluation: Specify the domain_id that matches your checkpoint's training configuration." It is set by `XVLAAddDomainIdProcessorStep(domain_id=...)`. The pretrained table maps Bridge=0, RT1=1, Calvin=2, libero=3, widowx-air=4, AIR-AGILEX-HQ=5, robotwin2=6, robocasa-human=7, VLABench=8, AGIBOT-challenge=9, AIR-AGILEX=10, AIRBOT=18. The docs say "choose one that most resembles your robot." — [LeRobot X-VLA docs](https://huggingface.co/docs/lerobot/xvla)
- `normalization_mapping` is identity for visual, state and action. `num_domains=30`. — [configuration_xvla.py](https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/policies/xvla/configuration_xvla.py)
- Phase II of the paper adapts by learning new soft prompts on a frozen backbone, using about 9M params, or 1% of the model. LeRobot's recommended recipe instead trains everything. — [LeRobot X-VLA docs](https://huggingface.co/docs/lerobot/xvla)
- The original repo uses 20-D EE6D actions (3 position, 6 rotation, 1 gripper, 10 padding) and zero-pads single-arm robots. It notes that "Proprioception must match training normalization." — [2toINF/X-VLA GitHub](https://github.com/2toINF/X-VLA)

### Inferences
- **[INFERENCE, important]** Identity normalization means the dataset's state and action should already be in a bounded range, such as radians, degrees/100, or a gripper value in 0–1. Raw 0–4095 ticks would give targets about 1000x larger than the pretrained scale. Either convert in the recorder or Station bridge, or add a normalization processor step. Use the same conversion in training and rollout.
- **[INFERENCE]** ElRobot is single-arm joint-space. Pretraining was mostly EE6D, so the action head prior transfers weakly. Expect to rely on full fine-tuning (the LeRobot default) rather than prompt-only adaptation, and expect to need more demos than the paper's headline results.
- **[INFERENCE]** With `auto`, the gripper is regressed with MSE like the joints. For a continuous gripper position that is fine. A custom action mode with BCE only makes sense for a binary gripper.
- **[INFERENCE]** Keep domain_id=0 at both train and inference for simplicity, or choose an unused ID below 30. Whatever you pick, the important part is that both sides match.

### Gaps
- I found no documented guidance on choosing an unused versus a resembling domain ID for a brand-new robot, beyond "choose one that most resembles".
- I did not confirm whether LeRobot's X-VLA pipeline adds a mean/std normalizer anywhere. The config says identity, so verify that by inspecting a saved processor.

## Q5: Training GPU memory, throughput, data and steps

### Takeaway
LeRobot classes X-VLA as a "Large VLA", at about 24–40 GB peak VRAM for batch 8 with AdamW. It says 24 GB is "tight at BS 1", which probably assumes fp32. bf16 is the documented OOM fix. I found no measured L4 step time for X-VLA, so whether a run fits overnight on a single L4 is plausible but **unverified**.

### Cited Findings
- From the hardware guide:
  - Large VLA group (`pi0`, `pi0_fast`, `pi05`, `xvla`, `wall_x`): peak VRAM ~24–40 GB at BS 8 with AdamW. Suggested GPU is "A100 40 GB+ (24 GB tight at BS 1)".
  - L4/A10G 24 GB has the "Same envelope" as a 4090.
  - Imitation learning typically converges in 5–10 epochs.
  - Reference wall-clock on a single L4: smolvla at BS 4 takes ~3–6 h for 5 epochs on 45k frames. A single A100 40GB runs pi0/pi05 at BS 4 in ~4–8 h.
  - The pi05 reference on 4xH100 had `update_s` 2.548 s per step at batch 32.

  — [LeRobot HW guide](https://huggingface.co/docs/lerobot/main/hardware_guide)
- HF Jobs: `--job.target=l4x1` selects an L4 24 GB, the default timeout is 48 h, and `--job.timeout=` overrides it. — [LeRobot HW guide](https://huggingface.co/docs/lerobot/main/hardware_guide)
- The original-codebase fine-tune of X-VLA in the FASTER paper took about 6–7 h on 8x A800 80GB. This comes from the search summary only; I did not read the paper. — [FASTER arXiv 2603.19199](https://arxiv.org/pdf/2603.19199)
- The official repo's command is `--iters 50000 --freeze_steps 1000 --warmup_steps 2000` with lr 1e-4. — [2toINF/X-VLA GitHub](https://github.com/2toINF/X-VLA)
- Community reference: 200 episodes, 20k steps at BS 16 on one GPU. — [zuoyerumeng/xvla-m2w-multitask-1gpu](https://huggingface.co/zuoyerumeng/xvla-m2w-multitask-1gpu)

### Inferences
- **[ESTIMATE]** Memory in bf16 with AdamW: weights about 1.8 GB, grads about 1.8 GB, Adam moments about 3.6–7.2 GB. That is roughly 8–11 GB before activations, so BS 4–8 with 1–2 cameras is plausible on 24 GB. A 3-camera setup at native 640x480 could fail. Check with the smoke run.
- **[ESTIMATE]** Throughput: X-VLA has about 0.9B params against pi05's ~3B, and an L4 has about 1/3 of an A100's bf16 throughput. A guess is about 0.7–1.5 s per step at BS 8. That makes 15k steps about 3–6 h and 20k steps about 4–8 h, which fits overnight. **Treat this as unverified.** Measure `update_s` over the first 100 steps and extrapolate.
- **[ESTIMATE]** For data, about 50 episodes for a single task is the common LeRobot starting point. 3k–20k steps is the documented range, and 5–10 epochs is the guide's rule of thumb. At 50 episodes × 30 s × 30 fps ≈ 45k frames, BS 8 and 8 epochs, that comes to about 45k steps. Expect to stop around 10k–20k steps because of the time budget.

### Gaps
- I found no measured X-VLA VRAM or step time on an L4, 4090 or A100 in LeRobot. The search turned up no GitHub issues documenting X-VLA OOMs on 24 GB.

## Q6: Inference VRAM, latency, control rate, async / RTC / remote server

### Takeaway
The only hard X-VLA latency numbers are from VLA-HWBench, which used the authors' code, 2x256² images, chunk 30 and BF16. One call takes **76.7 ms on a Jetson AGX Thor** and **206 ms on a Ryzen AI Max+**, against 646 ms and 922 ms in FP32. About 67–75% of that time is denoising, at about 4.9 ms per step on Thor.

**Always run bf16.** LeRobot's **remote policy server lists XVLA as validated on real hardware, but "chunk only"**, meaning no RTC. The local RTC docs name Pi0, Pi0.5 and SmolVLA, not X-VLA.

### Cited Findings
- VLA-HWBench results for X-VLA BF16 (authors' code):

  | Metric | Jetson AGX Thor | Ryzen AI Max+ PRO 395 |
  |---|---|---|
  | p50 latency per call | 76.7 ms | 206 ms |
  | p5–p95 | 75.8–78.8 ms | — |
  | Latency per action (chunk H=30) | 2.6 ms | — |
  | Vision + prefill | 19.1 ms | — |
  | Denoising | 51.7 ms | 154.3 ms |
  | Per-denoising-step cost | 4.9 ms | 15.2 ms |
  | Fixed overhead | 29 ms | — |
  | FP32 → BF16 | 646 ms → 76.7 ms (8.4x) | 922 ms → 206 ms |

  The setup was eager PyTorch with CUDA graphs off, one LIBERO-10 observation and two 256x256 images. No RTX or Orin results and no memory figures were reported. — [VLA-HWBench arXiv 2610.34717](https://arxiv.org/html/2610.34717)
- The same benchmark for comparison, on Thor: SmolVLA 191 ms and pi0.5 405 ms per call. — [VLA-HWBench](https://arxiv.org/html/2610.34717)
- A cross-GPU study has no X-VLA results. On an RTX 4090 it measured pi0.5 at 250 ms eager and 55.5 ms compiled. Per denoising step on the 4090, SmolVLA took 37 ms eager and 2.6 ms compiled. — [arXiv 2611.06710](https://arxiv.org/html/2611.06710)
- Remote inference:
  - "ACT, SmolVLA, XVLA, EVO1 and LaWAM checkpoints have run on real robots through this path."
  - Install with `uv sync --locked --extra remote --extra core_scripts --extra feetech`, then `lerobot-policy-server --config_path=server.yaml` and `lerobot-rollout --inference.type=remote --inference.mode=chunk --inference.chunk_merge=aligned …`.
  - "The robot driver must declare position-hold support" and "Unsupported robot or policy contracts are rejected at admission".
  - Disconnecting "may release torque according to the robot configuration".

  — [LeRobot remote inference docs](https://huggingface.co/docs/lerobot/main/en/remote_inference)
- The policy-support table row reads: "XVLA | Declares camera preparation and bounded state padding; chunk only. | Remote HW: `imstevenpmwork/xvla_super_chatton_2`." XVLA is not among the RTC-capable policies. — [remote_inference README](https://github.com/huggingface/lerobot/blob/main/src/lerobot/remote_inference/README.md)
- RTC was added in v0.4.2 for Pi0, SmolVLA and Pi0.5. The docs' RTC list names Pi0, Pi0.5 and SmolVLA. — [LeRobot RTC docs](https://huggingface.co/docs/lerobot/en/rtc); [releases](https://github.com/huggingface/lerobot/releases)
- The original repo's server is `model.run(processor, host="0.0.0.0", port=8000)`, which exposes `POST /act`. The request takes `proprio`, `language_instruction`, `image0..2`, `domain_id` and `steps`. — [2toINF/X-VLA GitHub](https://github.com/2toINF/X-VLA)

### Inferences
- **[ESTIMATE]** VRAM on the 4060 (8 GB): bf16 weights are about 1.8 GB, and activations at batch 1 are small, so inference should fit with room to spare. FP32 (about 3.6 GB) would fit too but is 4–8x slower, so set `dtype=bfloat16`.
- **[ESTIMATE]** Latency on the 4060: the RTX 4060 has bf16 tensor cores and roughly Thor-class or better memory bandwidth (272 GB/s, my figure). My guess is about 60–150 ms per 32-step chunk at 10 denoising steps in eager mode. With chunk 32 at 30 Hz, each chunk covers about 1.07 s, so even synchronous chunking would pause only about 0.1 s per chunk. Cutting `num_denoising_steps` (e.g. 10 to 5) saves roughly 5 ms per step removed, scaled from Thor. **Unverified; measure it.**
- **[INFERENCE]** ElRobot runs through Station rather than a LeRobot robot driver. The `lerobot-rollout` remote path needs a LeRobot `Robot` class that declares position hold, which is probably too much work for one day.
- **[INFERENCE]** The simplest deployment is a custom loop on the 4060: `XVLAPolicy.from_pretrained` → `make_pre_post_processors` → `predict_action_chunk`. Execute 16–32 actions of each chunk, convert units back to ST3215 ticks, and send them through Station with the `--max-delta-ticks`-style clamping kept in place. To avoid pauses, run inference in a background thread and do a simple aligned splice. True RTC is unavailable for X-VLA.

### Gaps
- I found no published X-VLA numbers for the RTX 4060, 4090 or Jetson Orin. I also found no memory footprint figure from any source, and no torch.compile result for X-VLA.

## Q7: The original X-VLA repo as an alternative path

### Takeaway
The original repo, 2toINF/X-VLA, supports full fine-tuning through `accelerate`, a LoRA script (`peft_train.py`) and an HTTP `/act` server. It assumes EE6D 20-D actions and a custom meta.json/handler data pipeline. For a joint-space custom arm on a deadline, the LeRobot port, with its `auto` mode and LeRobot datasets, is the lower-friction route.

### Cited Findings
- Install: `git clone https://github.com/2toinf/X-VLA.git; conda create -n XVLA python=3.10; pip install -r requirements.txt`. — [2toINF/X-VLA GitHub](https://github.com/2toINF/X-VLA)
- Fine-tune command, quoted exactly:
  ```
  accelerate launch --mixed_precision bf16 train.py --models '2toINF/X-VLA-Pt' \
    --train_metas_path /path/to/meta_files.json --learning_rate 1e-4 --learning_coef 0.1 \
    --iters 50000 --freeze_steps 1000 --warmup_steps 2000
  ```
  Here `--learning_coef` is the LR multiplier for soft prompts. No batch size value or GPU count is given. — [2toINF/X-VLA GitHub](https://github.com/2toINF/X-VLA)
- Custom data needs a per-domain `meta.json` and a loader with `iter_episode(traj_idx)`, registered in `datasets/domain_handler/registry.py` and `datasets/domain_config.py`. The built-in handlers are "lerobot", "h5py" and "scattered". LoRA training uses `peft_train.py`. — [2toINF/X-VLA GitHub](https://github.com/2toINF/X-VLA)
- How the two differ:

  | | Original repo | LeRobot port |
  |---|---|---|
  | Python | 3.10 | 3.12+ |
  | Action space | EE6D 20-D | `auto` / joint action registry |
  | VLM / LR split | Not stated | VLM at 0.1x LR |
  | Freezing | 1k-step freeze phase plus soft-prompt LR coefficient | Trains everything; the docs say matching official numbers may need a soft-prompt warm-up |
  | Serving | HTTP `/act` server | Remote server via Zenoh |
  | Conversion | — | ~1% performance drop on conversion to HF format |

  — [LeRobot X-VLA docs](https://huggingface.co/docs/lerobot/xvla); [2toINF/X-VLA GitHub](https://github.com/2toINF/X-VLA)

### Inferences
- **[INFERENCE]** The original repo's only clear advantage for this team is the ready LoRA script, in case full fine-tuning on the L4 runs out of memory. Its Python 3.10 environment conflicts with the team's LeRobot 3.12 environment, so it would need a separate environment.

### Gaps
- No batch-size or GPU-memory figures are published for the original repo's fine-tuning. I also did not inspect `peft_train.py` for its LoRA rank or target modules.
