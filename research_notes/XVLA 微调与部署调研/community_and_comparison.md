# X-VLA in practice: community experience and head-to-head comparison with SmolVLA and ACT on low-cost arms

Research date: 2026-12-03. Scope: is X-VLA (lerobot/xvla-base, 0.9B, Florence-2 backbone + flow matching) a safe choice for a one-night fine-tune on an 8-servo custom arm (ElRobot, joint-space), with about 50–100 teleop demos, an L4 for training and an RTX 4060 8 GB for inference?

Evidence labels: **[measured]** means a controlled eval with a stated protocol. **[anecdote]** means a single user report or forum post. **[claim]** means an author or marketing claim that nobody has independently checked.

## 1. Hub adoption: how many public X-VLA fine-tunes exist, and on which low-cost arms

### Takeaway
X-VLA has roughly 100 Hub models that declare `lerobot/xvla-base` as their base, and about 630 that carry the `xvla` tag. SmolVLA has about 8.6k declared fine-tunes and about 9.1k tagged models. Measured this way, X-VLA's community is about 15–85x smaller. Many of the X-VLA repos are smoke tests or LIBERO/RoboTwin sim runs. Only a handful are on SO-100/SO-101, and only one has a published success rate.

### Cited Findings
- I counted Hub models on 2026-12-03 with the HF API (`/api/models?filter=…`, paginated) **[measured, my own query]**: `base_model:finetune:lerobot/xvla-base` = **100**; tag `xvla` = **628**; search "xvla" = 886, "x-vla" = 950. `base_model:finetune:lerobot/smolvla_base` = **8,591**; tag `smolvla` = 9,136. Tag `pi05` = 3,740. `base_model:finetune:lerobot/pi05_base` = 1,000, which may be an API cap. Tag `act` = 13,670. — [HF models API, xvla-base finetunes](https://huggingface.co/models?other=base_model:finetune:lerobot/xvla-base)
- The first page of xvla-base fine-tunes is mostly smoke tests and sim runs, for example `danielyeh2026/xvla-cpu-smoke`, several `xvla-libero_10-*` repos, `arrow-hf/xvla-robotwin-*`, `Grigorij/Isaac_franka_xvla` and `VibeCuisine/vds-smoke-*`. A few are real-arm or low-cost-arm repos: `Gokulavelan/xvla-towel-folding-so101`, `JisooSong/lerobot_xvla_pickOrange` and `di-techinnova/xvla-pick-cup-0.1`. — [HF model list](https://huggingface.co/models?other=base_model:finetune:lerobot/xvla-base)
- SO-101, `alexhegit/so101-simstudio-lab01-pnp-xvla-agent193-10k` **[measured, single author, appears to be simulation ("SimStudio")]**: full fine-tune of all 879.5M parameters on 193 episodes (130,835 frames). 10k steps (~1.22 epochs) on 4× A30 with DDP, batch 4/GPU (effective 16), bf16, LR 1e-4 with 1k warmup and cosine decay. Final loss 0.008. Home20 eval: **47/60 final success** (15/20, 17/20 and 15/20 across 3 seeds). Actions are 6-D absolute joints, padded into the 20-D head. The card warns: "Do not send the raw 20-D model output directly to the robot." It also says the LeRobot v0.6.0 pin lacks xVLA, so a newer revision is needed, and that this is "not a general ranking". — [model card](https://huggingface.co/alexhegit/so101-simstudio-lab01-pnp-xvla-agent193-10k)
- SO-101, `twanghcmut/xvla-so101-left-arm-task3` **[measured offline only]**: trained on 159 episodes. It reports normalized MAE of 3.33% on **training-set** trajectories, against 7.72% for a "hold previous action" baseline. The author notes that this measures fit, not generalization, and that the proprio input is the previous action rather than the measured state. No real-robot success rate is given. — [model card](https://huggingface.co/twanghcmut/xvla-so101-left-arm-task3)
- SO-101 3/4-camera async inference with an X-VLA fine-tune is reported in LeRobot issue #2622, and `wvangils/xvla_put_hopje_in_pink_cup` exists on the Hub. Neither reports a success rate. — [lerobot#2622](https://github.com/huggingface/lerobot/issues/2622)
- XLeRobot: `zonglin11/xvla_xlerobot_clean_table` exists. A separate XLeRobot user reports very bad joint-space LoRA results (see section 2). — [HF](https://huggingface.co/zonglin11/xvla_xlerobot_clean_table); [X-VLA#58](https://github.com/2toinf/X-VLA/issues/58)

### Inferences
- X-VLA is a niche choice. Compared with SmolVLA and ACT, there are far fewer worked examples, copy-paste configs and people who have hit the same bug. In one night, a smaller community means slower debugging.
- I found no public X-VLA fine-tune on an arm with more than 6 joints in plain joint space (such as an 8-motor custom arm) that also reports a real success rate.

### Gaps
- The success rates of the SO-101 towel-folding, pick-orange and pick-cup repos are unknown; I did not open those cards.
- `pi05_base` = 1,000 may be truncated by the API.
- Of the 628 `xvla`-tagged models, I could not tell how many are real-robot runs.

## 2. Known issues: GitHub (huggingface/lerobot and 2toinf/X-VLA)

### Takeaway
The recurring problems are not crashes. They are silent integration mismatches: camera-slot and count mismatches, wrong action mode or control mode, processor or tokenizer length, sequence-length overflow, and gripper sigmoid handling. On top of these, several users report bad results when fine-tuning in **joint space** (the base is pretrained on EE6D), jerky or stuttering motion on real arms, and a reproducibility gap against the paper. These are exactly the risks for a custom 8-DoF joint-space arm.

### Cited Findings
**LeRobot integration bugs and friction**
- Camera count mismatch, 2-camera setup (#4245, opened 2026-07-30, still open; fix PR #4367 also open) **[anecdote + root-cause analysis]**. xvla-base expects 3 image slots. Training on 2 cameras with `--policy.empty_cameras=1` plus `--rename_map` works, but then `lerobot-rollout` fails with "Visual feature mismatch" and does not accept `--rename_map` or `--policy.empty_cameras`. The same reporter also saw the model output a default 20-D action instead of 6. `--policy.action_mode=auto` helps. — [lerobot#4245](https://github.com/huggingface/lerobot/issues/4245); [PR #4367](https://github.com/huggingface/lerobot/issues/4367)
- Async inference KeyError on camera names (#2622). The cause was a mismatch between the `image`/`image2` placeholders stored in the checkpoint config and the names used at inference. — [lerobot#2622](https://github.com/huggingface/lerobot/issues/2622)
- `ValueError: Sequence length 1254 exceeds max_len_seq=512` with 3 cameras (#2655). The pretrained positional embeddings stop at 512, so raising the limit at inference does not work. One root cause was a bad `tokenizer_max_length` in the saved processor (it should be 50). — [lerobot#2655](https://github.com/huggingface/lerobot/issues/2655); open fix [#3594](https://github.com/huggingface/lerobot/issues/3594)
- **Stuttering motion** (#2942, open, RTX 5060 Ti, AgileX Piper) **[anecdote, 2 users]**. X-VLA actions change step-wise and the arm moves in fits and starts. **ACT trained on the same dataset ran smoothly and completed the task.** A second user: "Very annoying bug." The same report appears in the official repo as #78. — [lerobot#2942](https://github.com/huggingface/lerobot/issues/2942); [X-VLA#78](https://github.com/2toinf/X-VLA/issues/78)
- 0% success on LIBERO-10 with the official `xvla-libero` checkpoint (#3401). The cause was a missing `--env.control_mode=absolute`. Related issue: Hub processor JSONs missing two pipeline steps, so "rollouts silently fail" (#3674). — [lerobot#3401](https://github.com/huggingface/lerobot/issues/3401); [lerobot#3674](https://github.com/huggingface/lerobot/issues/3674)
- Gripper bug for SO-101 (PR #3411, open). The `so101_bimanual` action space zeroes the gripper and applies a sigmoid at inference, while training uses MSE. This pins the gripper "in a half-open position regardless of intent". In custom action modes, continuous grippers must not use the sigmoid/BCE path. — [lerobot PR #3411](https://github.com/huggingface/lerobot/issues/3411)
- Weak language and visual grounding on a small dataset (#3607) **[anecdote]**. After 135 episodes, the attention heatmap shows that the model "only sees the orange cup" and ignores a new target object named in the instruction. — [lerobot#3607](https://github.com/huggingface/lerobot/issues/3607)
- Dependency friction: X-VLA import fails with transformers 5.4.0 (#3350). bf16 eval crashes in numpy conversion (#2956, fixed in #3241). LeRobot v0.6.1 rebased X-VLA onto native Transformers Florence-2 (#4089). — [lerobot#3350](https://github.com/huggingface/lerobot/issues/3350); [lerobot#2956](https://github.com/huggingface/lerobot/issues/2956); [lerobot#4089](https://github.com/huggingface/lerobot/issues/4089)
- Open documentation question (#2741): is `xvla-base` pretrain-only, or already domain-adapted? — [lerobot#2741](https://github.com/huggingface/lerobot/issues/2741)

**Official repo (2toinf/X-VLA, ~765 stars, ~100 issues)**
- **Joint-space fine-tuning works poorly** **[anecdotes, multiple users]**:
  - #58 "SUPER BAD RESULTS IN JOINT FORMAT": a LoRA fine-tune on a 17-D joint XLeRobot. "The robotic arm moves to a certain routine every time … whether i block the camera vision or not, the arm still goes the same routine."
  - #51 "Is there a joint base model?": another user replied that fine-tuning the base on joint data "did not go well".
  - #39: loading the pretrained model with a joint action dim gives a size mismatch. The maintainer said X-VLA-Pt "is trained with a bimanual EE6D action representation (20 dimensions)".
  - #76: the fine-tuned trajectory is "basically the same every time" even when the object moves.

  Sources: [X-VLA#58](https://github.com/2toinf/X-VLA/issues/58); [#51](https://github.com/2toinf/X-VLA/issues/51); [#39](https://github.com/2toinf/X-VLA/issues/39); [#76](https://github.com/2toinf/X-VLA/issues/76)
- **Reproducibility gap** (#100, 2026-09-21) **[anecdote]**. A researcher on a Dobot Nova2 trained X-VLA, π₀ and others on the same dataset: "X-VLA performed substantially worse than the alternative models". A commenter got 78% on LIBERO-Spatial with 10 demos, against a claimed 95%. See also #96 (RoboTwin randomized gap) and #80 (cannot reproduce VLABench). — [X-VLA#100](https://github.com/2toinf/X-VLA/issues/100); [#96](https://github.com/2toinf/X-VLA/issues/96); [#80](https://github.com/2toinf/X-VLA/issues/80)
- **Normalization** (#63). The official model is trained on **raw, non-normalized** absolute EE actions. The maintainer says normalization "rarely changes performance" in the absolute-EE setting and that they use a loss-scaling factor instead. That rationale does not obviously carry over to raw servo ticks or joint angles. — [X-VLA#63](https://github.com/2toinf/X-VLA/issues/63)
- Domain-ID ambiguity for new robots (#74: which of the 30 domain slots are free?). — [X-VLA#74](https://github.com/2toinf/X-VLA/issues/74)
- Limitations the authors state themselves **[claim]**: it "may struggle with precise positioning and may occasionally fail to execute accurate grasps". Limited reasoning, because the model is only 0.9B. — [X-VLA project page](https://sites.google.com/view/xvla)

**Positive anecdotes**
- A Discord user (quoted in the VLA-Handbook) said: "With xvla I was able to get some good results, but with pi fast, the arm just moves erratically" (own dataset). Another user was trying X-VLA LoRA, GR00T LoRA and ACT for pick-and-place with "no consensus best workflow". — [VLA-Handbook community notes D2/D23](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md)
- A VLA-Handbook audit lists the xvla loader as "clean" (it does not silently drop missing keys, unlike groot and wall_x), and xvla is unaffected by the `compile_model` NaN bug that hits SmolVLA, PI0 and PI05. — [VLA-Handbook #226/#256](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md); [lerobot#4178](https://github.com/huggingface/lerobot/issues/4178)

### Inferences
- The ElRobot is an 8-motor arm controlled in **joint space** (servo positions). That is the configuration with the most negative reports: the base is EE6D-pretrained, joint fine-tunes replay a fixed routine, and the policy ignores vision. Using `action_mode=auto` pads to 20-D and does not solve the representation mismatch.
- On a real arm, the stuttering issue means you probably need action chunk smoothing, temporal ensembling or RTC. That adds debugging time that ACT does not need.
- The camera-slot, rollout and processor problems would each cost an hour or more to diagnose at a hackathon.

### Gaps
- None of the joint-space failure reports gives a controlled ablation (EE vs joint on the same data), so the joint-space problem remains anecdotal.
- No maintainer response in #100 was visible at the time of research.

## 3. Practitioner and benchmark reports: X-VLA vs SmolVLA vs ACT

### Takeaway
The only controlled real-robot comparison I found that includes X-VLA is VLA-REPLICA (arXiv 2605.20774). On SO-101 with 50 demos per task, X-VLA scored **lower than SmolVLA and ACT**: in-distribution 0.14 vs 0.26 vs 0.18; out-of-distribution 0.075 vs 0.30 vs 0.075. The other low-cost-arm benchmarks leave X-VLA out. Among them, ACT and SmolVLA trade places, and π0.5 leads.

### Cited Findings
- **VLA-REPLICA** (arXiv 2605.20774) **[measured]**. Setup: 6-DoF SO-101, RealSense D455 top camera plus a wrist webcam, ~$1,050. 10 tasks × 50 expert demos (500 total), 5 runs per task, LeRobot implementations with default optimizer settings. All models were trained for 40K steps with chunk 32. X-VLA used batch 128 on 4× A6000 Ada with the vision encoder trainable. SmolVLA used batch 128 on 4× A6000 Ada. ACT used batch 128 on 2× A6000 Ada, from scratch. **ID avg: π0.5 0.54, π0 0.34, SmolVLA 0.26, ACT 0.18, DiT-D 0.16, X-VLA 0.14, DiT-F 0.12. OOD avg: π0.5 0.35, SmolVLA 0.30, π0 0.30, ACT 0.075, X-VLA 0.075.** X-VLA scored 0.00 on Stack Block and Press Button. The paper does not explain why X-VLA underperformed, and does not say whether it used joint or EE actions. The authors report that results reproduced on a second independently built setup. — [VLA-REPLICA](https://arxiv.org/html/2605.20774)
- **ArmnetBench v0.1** (arXiv 2607.24481) **[measured; no X-VLA]**: SO-101 arm farm, 50 demos per task, 12 tasks. Strict success: π0.5 47.6%, π0 35.1%, GR00T N1.7 29.4%, Diffusion Policy 26.7%, ACT 19.2%, MolmoAct 2 18.9%, SmolVLA 15.0%. — [ArmnetBench](https://arxiv.org/html/2607.24481v1)
- **SO-101 failure/recovery benchmark** (arXiv 2606.08881) **[measured; no X-VLA]**: SmolVLA 32.5%, ACT 33.75%, Wall-X 51.25%, π0.5 best. "Highly task-dependent". — [arXiv 2606.08881](https://arxiv.org/html/2606.08881)
- **Demo scaling, 12→200 demos** (arXiv 2610.37170) **[measured; no X-VLA, per search summary]**: ACT rose from 1/40 at 12 demos to 37/40 at 100 demos. SmolVLA peaked around 50 demos and then declined. — [arXiv 2610.37170](https://arxiv.org/html/2610.37170)
- **SEVO** (arXiv 2605.11114) **[measured; no X-VLA, per search summary]**: under a background change, SmolVLA fell from 79% to 12% while ACT fell from 90% to 86%. Episode counts were unequal (80 vs 120). — [SEVO](https://arxiv.org/pdf/2605.11114)
- Dobot Nova2: X-VLA was "substantially worse" than π₀ on the same dataset **[anecdote]**. — [X-VLA#100](https://github.com/2toinf/X-VLA/issues/100)
- Piper arm: X-VLA stuttered while ACT on the same data "runs smoothly and successfully completes the target tasks" **[anecdote]**. — [lerobot#2942](https://github.com/huggingface/lerobot/issues/2942)
- Hackathon write-ups: I found **no** hackathon report (LeRobot worldwide hackathon, Seeed, etc.) that used X-VLA. The SO-100 hackathon reports I found used ACT, SmolVLA or GR00T. — [VLA-Handbook notes](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md); [Hackaday GR00T on SO-100](https://hackaday.io/project/204187-chefmate-kitchen-robot-using-vla-act-diffusion/log/243775-fine-tuning-gr00t-n15-for-so-100-robot-arm-manipulation)
- Community guidance (VLA-Handbook decision tree) **[opinion]**: "If you have multiple robots → X-VLA; if you only have SO-101 → SmolVLA or ACT". — [VLA-Handbook](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md)

### Inferences
- The independent real-robot evidence on low-cost arms does not support picking X-VLA over ACT or SmolVLA. It is weak and leans negative: one controlled benchmark puts X-VLA last among the VLAs, plus several anecdotes.
- ACT remains the most data-efficient, smoothest and most robust baseline for a single task with about 50–100 demos. SmolVLA is the cheapest option when language conditioning or OOD robustness matters.

### Gaps
- I found no measurements of X-VLA's robustness to lighting or position changes on a low-cost arm, beyond VLA-REPLICA's OOD average.
- I found no measurement of X-VLA's language-following on a low-cost arm (only the #3607 anecdote).
- Reddit, X/Twitter and Discord were not directly searchable. The only Discord material I have comes second-hand from the VLA-Handbook.

## 4. Practical comparison table (X-VLA vs SmolVLA vs ACT for a low-cost arm)

### Takeaway
X-VLA is about 2x SmolVLA's size and about 17x ACT's. Its training VRAM class (24–40 GB at batch 8, AdamW) fits on an L4 (24 GB) only with bf16 plus a small batch or partial freezing. A 5k–20k step full fine-tune is several hours, compared with well under an hour for ACT. Inference in bf16 (~1.8 GB of weights) should fit on an 8 GB 4060, but its 10-step flow denoising is slower than ACT's.

### Cited Findings
| | ACT | SmolVLA | X-VLA |
|---|---|---|---|
| Params | ~52M ([VLA-Handbook](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md)) | ~450M ([same](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md)) | 0.9B, i.e. 879.5M ([LeRobot docs](https://huggingface.co/docs/lerobot/xvla); [alexhegit card](https://huggingface.co/alexhegit/so101-simstudio-lab01-pnp-xvla-agent193-10k)) |
| Train VRAM (BS 8, AdamW, LeRobot hardware guide) | ~2–6 GB | ~10–16 GB | ~24–40 GB, "Large VLA" class ([LeRobot v0.6.0 hardware guide, via VLA-Handbook #199](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md)); docs recommend `dtype=bfloat16` "to not hit OOM" ([docs](https://huggingface.co/docs/lerobot/xvla)) |
| Typical train time | 4090: ~30–60 min for 5 epochs ([hardware guide via VLA-Handbook](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md)) | 4×H100, 5k steps, BS 32, ~50 eps: 27m49s ([same](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md)) | Not reported for xvla. Docs suggest 20k steps (3k for the bimanual SO-101 example) ([docs](https://huggingface.co/docs/lerobot/xvla)). The 193-episode SO-101 run used 10k steps on 4×A30 ([card](https://huggingface.co/alexhegit/so101-simstudio-lab01-pnp-xvla-agent193-10k)). The same guide puts pi05 (same VRAM class) at 3h41m on 4×H100 for 5k steps. |
| Inference latency | Fast; no VLM | ~450M; async inference recommended | 10 flow denoising steps by default ([docs](https://huggingface.co/docs/lerobot/xvla)). Jetson AGX Orin: X-VLA 387.5 ms per inference, 173 ms with AdaVLA, vs π0.5 958.5 ms ([AdaVLA via VLA-Handbook A17](https://github.com/sou350121/VLA-Handbook/blob/main/deployment/community_field_notes_english.md)). Stutter reports on real arms ([#2942](https://github.com/huggingface/lerobot/issues/2942)). |
| Language conditioning | None | Yes | Yes (Florence-2), but weak grounding with 135 eps ([#3607](https://github.com/huggingface/lerobot/issues/3607)) |
| Action space fit for a servo arm | Native joint | Native joint (pad to 32) | Pretrained EE6D 20-D. Joint space through `auto` padding. Several bad joint-space reports ([X-VLA#58](https://github.com/2toinf/X-VLA/issues/58), [#39](https://github.com/2toinf/X-VLA/issues/39)) |
| Real low-cost-arm success (VLA-REPLICA, SO-101, 50 demos/task) | ID 0.18 / OOD 0.075 | ID 0.26 / OOD 0.30 | ID 0.14 / OOD 0.075 ([VLA-REPLICA](https://arxiv.org/html/2605.20774)) |
| Community size (Hub fine-tunes) | 13.7k `act`-tagged | ~8.6k declared fine-tunes | ~100 declared fine-tunes ([HF](https://huggingface.co/models?other=base_model:finetune:lerobot/xvla-base)) |
| Maturity | Most mature | Mature, many tutorials | In LeRobot since v0.5 (2026-03). Open camera/rollout bugs (#4245, #4367, #3594) as of Dec 2026 ([lerobot issues](https://github.com/huggingface/lerobot/issues/4245)) |

### Inferences
- **L4 (24 GB) training:** full X-VLA fine-tuning is at the low edge of the 24–40 GB class. It should be feasible with bf16 and a small batch (2–4), and/or a reduced chunk size, gradient checkpointing or a frozen VLM. Expect a few hours for 5k–10k steps on one L4. This is an estimate, not measured.
- **RTX 4060 8 GB inference:** 0.9B weights in bf16 are about 1.8 GB, so inference should fit, but latency will probably be a few hundred ms per chunk. That is plausible with chunking, but untested on a 4060.

### Gaps
- No published single-L4 X-VLA training time and no measured RTX 4060 X-VLA latency or VRAM.
- The VRAM bands come from LeRobot's hardware guide, quoted through VLA-Handbook. I did not open the guide itself.

## 5. X-VLA with small datasets (≤100 episodes) on a new embodiment

### Takeaway
The paper's data-efficiency claims are about **in-pretraining-distribution** domains: LIBERO is a domain the base already knows, at 91.1% with 10 demos (PEFT). The only claim on an **unseen** embodiment is AIRBOT, which used 200 demos. I found no independent evidence that X-VLA works with 100 or fewer demos on a new joint-space embodiment. The only controlled low-cost-arm result at 50 demos/task (VLA-REPLICA) is poor.

### Cited Findings
- Paper Table 6 **[claim]**: PEFT X-VLA on LIBERO averages 92.8% with 50 demos and 91.1% with 10. — [X-VLA paper](https://arxiv.org/html/2510.10274v1)
- LIBERO already has a dedicated domain ID (3) in `xvla-base`'s training domains, so it is not a new embodiment. — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)
- An independent attempt at LIBERO-Spatial with 10 demos got 78%, against a claimed ~95%. — [X-VLA#100 comment](https://github.com/2toinf/X-VLA/issues/100)
- AIRBOT, unseen in pretraining: "only 200 demonstrations for a cloth-picking task … challenging low-resource setting". Cloth folding (Soft-FOLD) used 1,200 demos. Pretraining took 64 A100s for ~4 days. — [X-VLA paper](https://arxiv.org/html/2510.10274v1)
- SO-101 with 50 demos per task, 10 tasks: X-VLA averaged 14% in-distribution. — [VLA-REPLICA](https://arxiv.org/html/2605.20774)
- 135 episodes: the model ignores new target objects named in language. — [lerobot#3607](https://github.com/huggingface/lerobot/issues/3607)
- The best low-cost-arm X-VLA result I found (47/60) used 193 episodes, 10k steps on 4×A30, and appears to be in simulation. — [alexhegit card](https://huggingface.co/alexhegit/so101-simstudio-lab01-pnp-xvla-agent193-10k)

### Inferences (overall verdict for the hackathon)
- **X-VLA is not a safe primary choice** for a one-night fine-tune on an 8-servo joint-space custom arm with 50–100 demos, one L4 and an 8 GB 4060. The reasons:
  1. The EE6D-pretrained base does not match joint-space control, and joint-space fine-tunes have the most negative reports.
  2. The only controlled low-cost-arm benchmark ranks it below both ACT and SmolVLA.
  3. Rollout has open camera and processor integration bugs.
  4. There are stutter reports on real arms.
  5. Training takes hours on one L4.
  6. The community is small (~100 fine-tunes vs ~8.6k for SmolVLA).
- **Recommended order:**
  - ACT is the primary choice: fastest, smoothest and most data-efficient at 50–100 demos.
  - SmolVLA comes second, if language conditioning is needed.
  - X-VLA only as an optional stretch experiment, if there is spare GPU time after ACT works. In that case:
    - Use `action_mode=auto` and absolute joint targets.
    - Use a custom action mode without the gripper sigmoid.
    - Use bf16 and check `tokenizer_max_length`.
    - Keep the camera keys and `empty_cameras` consistent between training and rollout.

### Gaps
- I found no X-VLA result on any 7+ DoF hobby or servo arm.
- I found no ablation of EE vs joint action space for X-VLA fine-tuning on new robots.
