# X-VLA: Architecture, Training Recipe and Reported Results

Sources used most: the arXiv paper v1 ([arXiv HTML 2510.10274v1](https://arxiv.org/html/2510.10274v1)), the official repo ([2toinf/X-VLA](https://github.com/2toinf/X-VLA)), the LeRobot docs ([huggingface.co/docs/lerobot/xvla](https://huggingface.co/docs/lerobot/xvla)), VLA-HWBench ([arXiv 2610.34717v2](https://arxiv.org/pdf/2610.34717)) and "What Are We Actually Benchmarking in Robot Manipulation?" ([arXiv 2606.04233v1](https://arxiv.org/html/2606.04233v1)).

Caveat on the arXiv HTML: its main results table (Table 2) came out of extraction flattened. Columns were re-aligned using the column count, the appendix text and the official README. Where that alignment is an inference, it is flagged.

## Q1. Who released X-VLA, when, licence, size and variants

### Takeaway
X-VLA comes from Tsinghua AIR and Shanghai AI Lab. It appeared on arXiv on 11 Oct 2025 (2510.10274) and was published at ICLR 2026. Code is Apache-2.0. There is only one size, X-VLA-0.9B (0.88B parameters as loaded). The checkpoints differ only in the benchmark or robot they were fine-tuned for. I found no X-VLA v2 or 1.5 as of Dec 2026.

### Cited Findings
- Title: "X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model". arXiv 2510.10274v1, submitted 11 Oct 2025 — [arXiv](https://arxiv.org/html/2510.10274v1)
- Authors: Jinliang Zheng, Jianxiong Li, Zhihao Wang, Dongxiu Liu, Xirui Kang, Yuchun Feng, Yinan Zheng, Jiayin Zou, Yilun Chen, Jia Zeng, Jiangmiao Pang, Ya-Qin Zhang, Jingjing Liu, Tai Wang, Xianyuan Zhan. Affiliations are Institute for AI Industry Research (AIR), Tsinghua University, plus Shanghai AI Lab; Zhihao Wang is also at Peking University. Corresponding authors: Xianyuan Zhan and Tai Wang — [arXiv](https://arxiv.org/html/2510.10274v1)
- Published at ICLR 2026 (proceedings pp. 60580–60606) — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/630d293833e09e1ecd892a898a20b074-Abstract-Conference.html); page range from the VLA-HWBench reference list, [arXiv 2610.34717](https://arxiv.org/pdf/2610.34717)
- Code: github.com/2toinf/X-VLA, Apache License 2.0 ("copyright 2025 2toINF"). README news items: accepted to ICLR 2026, natively integrated into LeRobot, Champion of the AgiBot World Challenge @ IROS 2025, LoRA fine-tuning code and checkpoints released — [GitHub](https://github.com/2toinf/X-VLA)
- Size: the paper reports a single model, X-VLA-0.9B, with 24 Transformer blocks and hidden size 1024 — [arXiv](https://arxiv.org/html/2510.10274v1). LeRobot config: hidden_size 1024, depth 24, num_heads 16 — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla). VLA-HWBench measured 0.88B parameters for the loaded BF16 model — [VLA-HWBench Table 2](https://arxiv.org/pdf/2610.34717)
- Checkpoints from the official HF org 2toINF: X-VLA-Pt (pretrained base), X-VLA-AgiWorld-Challenge, X-VLA-Calvin-ABC_D, X-VLA-Google-Robot, X-VLA-Libero, X-VLA-VLABench, X-VLA-RoboTwin2, X-VLA-WidowX, X-VLA-SoftFold, and LoRA adapters (libero-spatial/object/goal/long-peft, simpler-widowx-peft) — [GitHub](https://github.com/2toinf/X-VLA)
- LeRobot mirrors: lerobot/xvla-base, xvla-libero, xvla-widowx, xvla-folding, xvla-agibot-world, xvla-google-robot — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)
- Adoption snapshot on 2026-09-26: the repo had 733 GitHub stars and 2toINF/X-VLA-Libero had 12,303 all-time downloads. For comparison, lerobot/smolvla_libero had 68,467 and lerobot/pi05_libero_finetuned_v044 had 174,582 — [VLA-HWBench Table 5](https://arxiv.org/pdf/2610.34717)

### Inferences
- The "0.88 vs 0.9B" difference is rounding. There is no second size to choose from.
- The org name "2toINF" (repo 2toinf/X-VLA) belongs to the first author's group. The checkpoints are first-party.

### Gaps
- A targeted search found no X-VLA v2 or X-VLA-1.5. Only ICLR acceptance and LeRobot integration were announced in 2026 ([GitHub](https://github.com/2toinf/X-VLA)). I did not check the GitHub releases page or the project page directly.
- The exact arXiv revision history (v2+ changes) was not checked.

## Q2. Architecture

### Takeaway
X-VLA is a Florence-2-Large vision-language encoder feeding a plain 24-layer Transformer encoder, trained as a **flow-matching** action generator. Each data source or embodiment gets its own small set of learnable "soft prompt" tokens and its own input/output projections. That is how it absorbs differences in hardware, cameras and action space. The default action space is absolute end-effector pose: xyz, 6D rotation and gripper, padded to 20-D. It predicts chunks of about 30 actions with 10 denoising steps.

### Cited Findings
- **Backbone:** the paper names "Florence-Large" as the vision-language encoder and cites Florence-2 — [arXiv](https://arxiv.org/html/2510.10274v1). The HF model cards list microsoft/Florence-2-large as base model — [HF 2toINF/X-VLA-Libero](https://huggingface.co/2toINF/X-VLA-Libero)
- **Soft prompts:** each data source (hardware setup) gets its own set of learnable embeddings. They are randomly initialised, optimised end-to-end, and injected early in the network so they guide multimodal fusion from the earliest layers — [arXiv](https://arxiv.org/html/2510.10274v1). LeRobot says X-VLA "treats each hardware setup as a 'task' and encodes it using a small set of learnable embeddings" — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)
- Soft-prompt size: len_soft_prompts = 32 tokens per domain, num_domains = 30 slots — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)
- Domain IDs used by xvla-base / fine-tunes: Bridge 0, RT1 1, Calvin 2, libero 3, widowx-air 4, AIR-AGILEX-HQ 5, robotwin2 6, robocasa-human 7, VLABench 8, AGIBOT-challenge 9, AIR-AGILEX 10, AIRBOT 18 — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)
- **Action head:** flow matching with an optimal-transport linear path, integrated with Euler steps. Action outputs pass through domain-specific output projections — [arXiv](https://arxiv.org/html/2510.10274v1). Default num_denoising_steps = 10 — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla); the official client example also uses 10 steps — [GitHub](https://github.com/2toinf/X-VLA)
- **Action chunk:** the paper's "intention abstraction" predicts 30 anchor points covering the next ~4 s — [arXiv](https://arxiv.org/html/2510.10274v1). The official client example returns 30 actions of 20-D — [GitHub](https://github.com/2toinf/X-VLA). VLA-HWBench measured H = 30, all 30 executed per call, in the authors' LIBERO eval — [VLA-HWBench Table 4](https://arxiv.org/pdf/2610.34717). The LeRobot port defaults to chunk_size = 32, n_action_steps = 32 — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)
- **Action representation:** Cartesian EEF xyz, absolute rotation in Rotate6D, binary gripper. Loss is MSE on position and rotation, BCE on the gripper — [arXiv](https://arxiv.org/html/2510.10274v1). "EE6D" = 3 pos + 6 rot + 1 gripper + 10 padding = 20-D; single-arm robots are zero-padded, so two arms fit in 20-D — [GitHub](https://github.com/2toinf/X-VLA)
- Fine-tuning control spaces: Abs EEF for CALVIN, LIBERO, RoboTwin-2.0, VLABench, BridgeData and SoftFold. Rel XYZ + Abs Rot for Fractal / Simpler-Google, "because absolute parameterizations are sensitive to visual domain shifts" — [arXiv appendix](https://arxiv.org/html/2510.10274)
- LeRobot also offers `joint` (14-D), `so101_bimanual` (12-D real, padded to 20) and `auto` modes. In `auto`, the dataset's action dimension is read, padded to max_action_dim = 20, and the loss is computed only on the real dimensions — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)
- **Proprioception:** joint positions / EEF poses are concatenated with the noisy action chunk and the flow-matching time embedding, then linearly projected — [arXiv](https://arxiv.org/html/2510.10274v1). LeRobot: use_proprio = True, max_state_dim = 32 — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)
- **Cameras:** the main fixed view and the language instruction go through the full VLM. Auxiliary views, such as wrist cameras, go only through the shared vision backbone — [arXiv](https://arxiv.org/html/2510.10274v1). LeRobot exposes num_image_views (example: 3) and `empty_cameras` to zero-pad missing views — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla). The authors' LIBERO eval uses 2 views — [VLA-HWBench Table 4](https://arxiv.org/pdf/2610.34717)
- Images are 224×224 in pretraining — [arXiv appendix](https://arxiv.org/html/2510.10274). Preprocessing requires ImageNet normalisation — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)

### Inferences
- The soft prompt is essentially a learned embodiment token sequence, similar to prefix-tuning. A new robot means a new prompt plus new input/output projections, while the shared backbone stays the same.
- ElRobot has 8 motors per arm (7+1 DoF). Joint control would be 8-D for one arm, or 16-D for two arms if they were treated as one, which is above the 14-D `joint` preset. The `auto` mode with max_action_dim = 20 would cover a single 8-D arm. Pretraining was in EEF space, though, so joint-space fine-tuning departs from the pretraining distribution. The organisers' integration will decide this.

### Gaps
- The exact number of camera views at pretraining, and the per-embodiment view counts in the real-robot experiments, were not in the text I could extract.
- The deployment chunk length is not stated in the paper text. 30 (authors' code) and 32 (LeRobot) both appear.

## Q3. Pretraining data and compute

### Takeaway
X-VLA was pretrained on about 290K episodes from AgiBot, DROID and RoboMind: seven platforms across five arm types, single-arm and bimanual. The run was 200K iterations at global batch 1024 on 64 A100s for about 4 days.

### Cited Findings
- About 290K episodes from DROID, RoboMind and AgiBot (Agibot-beta), "seven platforms across five types of robotic arms (single-arm to bi-manual)" — [arXiv](https://arxiv.org/html/2510.10274v1); [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)
- Mixture, as trajectories with sampling weight: AGIBOT 141K / 0.40; Droid-Left 45K / 0.15 and a second Droid entry 45K / 0.15 (the table lists "Droid-Left" twice, probably Left/Right); RoboMind-Franka 19K / 0.10; RoboMind-Dual-Franka 2K / 0.03; RoboMind-UR 25K / 0.10; RoboMind-Agilex 11K / 0.07 — [arXiv appendix](https://arxiv.org/html/2510.10274). These sum to about 288K, consistent with ~290K.
- Compute: 64 NVIDIA A100, about 4 days, global batch 1024, 200K iterations, bf16. AdamW (β1 0.9, β2 0.95), lr 1e-4, weight decay 0.01. ColorJitter(0.2, 0.2, 0.2, 0) — [arXiv appendix](https://arxiv.org/html/2510.10274)
- Validation: held-out AGIBOT-beta, 189 tasks × 3 trajectories, average ℓ1 action error — [arXiv appendix](https://arxiv.org/html/2510.10274)

### Inferences
- The pretraining has no WidowX/Bridge, Google Robot, LIBERO or SO-100-style low-cost arms. All benchmark embodiments are therefore adapted in Phase II. Pretraining is roughly 64 × 96 ≈ 6,100 A100-hours, about two orders of magnitude below π0-class models. That last comparison is my inference; I did not verify π0 compute here.

### Gaps
- The total number of hours of robot data is not stated.

## Q4. Fine-tuning to a new embodiment (per the paper and official code)

### Takeaway
The paper's recipe has two steps. First a new soft prompt (and action head) is warmed up with the backbone frozen for about 1K iterations. Then everything is trained jointly, with the VLM at 0.1× learning rate. Benchmark fine-tunes use batch 128 for 60K steps. A LoRA variant trains about 9M parameters (~1%) and gets close to π0. LeRobot recommends full fine-tuning with the VLM unfrozen, from 3K to 20K steps in its examples.

### Cited Findings
- Two-step adaptation: (1) "prompt warm-up", where a new soft prompt is trained with the pretrained backbone frozen; (2) "joint policy adaptation", where backbone and prompt are trained together — [arXiv](https://arxiv.org/html/2510.10274v1)
- Appendix detail: the first 1,000 iterations update only the soft prompts and action heads; then a 1,000-iteration warm-up restores the LR for joint training — [arXiv appendix](https://arxiv.org/html/2510.10274)
- Per-benchmark fine-tuning: CALVIN, LIBERO, RoboTwin-2.0, VLABench and BridgeData use batch 128 for 60K steps. FractalData (Google robot) uses batch 256 for 50K. SoftFold uses batch 256 for 400K. PEFT experiments use batch 128 for 40K — [arXiv appendix](https://arxiv.org/html/2510.10274)
- Official training command: `accelerate launch --mixed_precision bf16 train.py` from 2toINF/X-VLA-Pt with lr 1e-4, `--learning_coef 0.1` (LR multiplier), 50,000 iterations, 1,000 freeze steps, 2,000 warmup steps. A new dataset needs a meta.json and a domain handler; built-in handlers are lerobot, h5py and scattered. `peft_train.py` covers LoRA — [GitHub](https://github.com/2toinf/X-VLA)
- LeRobot: "the VLM must be trained with only 1/10 of the base learning rate, while all other components use the full LR"; "This LR ratio is crucial". Matching the official numbers "may require an additional warm-up LR schedule for soft-prompts". Recommended flags: freeze_vision_encoder=false, freeze_language_encoder=false, train_policy_transformer=true, train_soft_prompts=true, dtype=bfloat16 to avoid OOM. Examples use `--steps=20000` (generic) and `--steps=3000` (bimanual SO-101) — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)
- Note the contradiction: the LeRobot overview text says Phase II adapts "simply by learning a new set of prompts, while keeping the backbone frozen", but its recommended practice is to unfreeze everything — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla). The paper's headline numbers come from full joint adaptation; the frozen-backbone + LoRA path is the PEFT variant.
- PEFT: LoRA with about 9M trainable parameters (~1% of the model) — [arXiv](https://arxiv.org/html/2510.10274v1). The paper claims "93% on LIBERO and 54% on Simpler-WidowX", comparable to π0 with "300× fewer trainable parameters" — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla); [arXiv](https://arxiv.org/html/2510.10274v1)
- Demo counts: LIBERO PEFT uses the standard 50 demos per task. A 10-demo ablation on LIBERO PEFT gives an average of 91.1 vs 92.8 with 50 demos — [arXiv Table 6](https://arxiv.org/html/2510.10274v1). Real robots: AIRBOT, unseen in pretraining, used 200 cloth-picking demos for PEFT. Soft-Fold used about 1,200 episodes, collected DAgger-style with ACT retrained every 100 episodes to target failures — [arXiv appendix](https://arxiv.org/html/2510.10274). RoboTwin2 checkpoint: "50 demos per task" — [GitHub](https://github.com/2toinf/X-VLA)
- Baseline compute for context, from the same appendix: π0 Soft-Fold fine-tune used batch 32 on 4 A100s, about 60 h, 150K steps. π0 LoRA (rank 16/32) used batch 32 on 4 A800s, about 7 h, 30K steps. ACT from scratch on Soft-Fold used batch 256 on 8 A100s, about 1M steps — [arXiv appendix](https://arxiv.org/html/2510.10274)

### Inferences
- For a hackathon with roughly 50 to 200 demos and limited GPU hours, the LeRobot path (`policy.type=xvla`, `action_mode=auto`, full fine-tune in bf16, a few thousand to 20K steps) is the practical one. The paper's 60K-step × batch-128 recipe is about 7.7M samples, which is probably out of reach in a day.
- When adding ElRobot, pick an unused domain_id or the closest existing one, and keep it identical in training and rollout. This is the same consistency rule as LeRobot camera keys.

### Gaps
- LoRA rank/alpha for X-VLA's own PEFT were not in the extracted text.
- GPU memory needs for fine-tuning were not stated by the official sources.

## Q5. Official reported results (with baselines from the same tables)

### Takeaway
On simulation, X-VLA-0.9B with full per-benchmark fine-tuning reports the best or near-best numbers in the paper's comparison table. Highlights: LIBERO average 98.1 (π0 94.1, SmolVLA 88.8, OpenVLA-OFT 97.1), Simpler-WidowX 95.8 (π0 27.8), RoboTwin-2.0 Easy/Hard 70.0/39.0 (π0 46.4/16.4), and CALVIN ABC→D 4.43, which is below FLOWER's 4.53. π0.5 does not appear in the paper's table. Real-robot claims are mostly qualitative, plus a cloth-folding claim of about 100% success at 33 folds per hour.

### Cited Findings
**Main table (Table 2, "Comparison of specialize and generalize models on simulation benchmarks")** — [arXiv](https://arxiv.org/html/2510.10274v1). Columns: Simpler Google VM / VA / WidowX; LIBERO Spatial / Object / Goal / Long / Avg; CALVIN ABC→D (average length); RoboTwin-2.0 Easy / Hard; VLABench (PS); NAVSIM (PDMS). The extracted header said "RoboTwin Easy/Hard/Avg", but the cell count, the appendix (VLABench avg 51.1, NAVSIM PDMS 87.3) and the README (VLABench 51.1) show the columns are RoboTwin Easy, RoboTwin Hard, VLABench, NAVSIM. I re-aligned them on that basis.

| Model | Size | Simpler VM | Simpler VA | WidowX | LIB-Spatial | LIB-Object | LIB-Goal | LIB-Long | LIB-Avg | CALVIN | RoboTwin Easy | RoboTwin Hard | VLABench | NAVSIM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **X-VLA** | 0.9B | 80.4 | 75.7 | 95.8 | 98.2 | 98.6 | 97.8 | 97.6 | 98.1 | 4.43 | 70.0 | 39.0 | 51.1 | 87.3 |
| π0 | 3B | 58.8 | 56.8 | 27.8 | 96.8 | 98.8 | 95.8 | 85.2 | 94.1 | – | 46.4 | 16.4 | 37.8 | – |
| π0+FAST | 3B | 61.9 | 60.5 | 39.5 | 96.4 | 96.8 | 88.6 | 60.2 | 85.5 | – | – | – | 34.1 | – |
| SmolVLA | "2B" (as printed) | – | – | – | 93.0 | 94.0 | 91.0 | 77.0 | 88.8 | – | – | – | – | – |
| GR00T-N1 | 3B | 45.0 | 48.4 | – | 94.4 | 97.6 | 93.0 | 90.6 | 93.9 | – | – | – | 39.7 | – |
| OpenVLA | 7B | – | – | 8.3 | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 | – | – | – | – | – |
| OpenVLA-OFT | 7B | 63.0 | 54.3 | 31.3 | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 | – | – | – | – | – |
| Octo | 0.1B | 16.8 | 1.1 | 23.4 | 78.9 | 85.7 | 84.6 | 51.1 | 75.1 | – | – | – | – | – |
| MemoryVLA | 7B | 77.7 | 72.7 | 71.9 | 98.4 | 98.4 | 96.4 | 93.4 | 96.7 | – | – | – | – | – |
| FLOWER | 1B | – | – | 40.0 | 97.1 | 96.7 | 95.6 | 93.5 | 95.7 | 4.53 | – | – | – | – |
| UniVLA | 9B | – | – | 69.8 | 95.4 | 98.8 | 93.6 | 94.0 | 95.4 | 4.41 | – | – | – | 81.7 |
| DD-VLA | 7B | 71.2 | 64.1 | 49.3 | 97.2 | 98.6 | 97.4 | 92.0 | 96.3 | – | – | – | – | – |
| Prior SOTA (max) | – | 78.0 | 72.7 | 71.9 | 98.4 | 98.8 | 97.9 | 94.5 | 97.1 | 4.53 | 46.4 | 16.4 | 39.7 | 81.7 |

- The extraction placed OpenVLA's "8.30" next to the CALVIN column. By cell count it belongs to Simpler-WidowX (8.3%). UniVLA's 69.8 likewise belongs to WidowX. This is my re-alignment.
- The paper's SmolVLA LIBERO row (93.0/94.0/91.0/77.0, avg 88.8) is copied from the SmolVLA paper, which reports these for its 2.25B variant. Its 0.45B LIBERO model is the one most people use; VLA-HWBench lists SmolVLA at 0.45B — [VLA-HWBench Table 2](https://arxiv.org/pdf/2610.34717). The size label "2B" in X-VLA's table is as printed.
- No π0.5 numbers appear in X-VLA's table — [arXiv](https://arxiv.org/html/2510.10274v1).
- VLABench breakdown for X-VLA: In-Distribution 67.8, Cross-Category 25.1, Common-Sense 48.2, Semantic-Instruction 63.1, avg 51.1 — [arXiv appendix](https://arxiv.org/html/2510.10274)
- NAVSIM (autonomous driving, PDMS): X-VLA 87.3 vs Transfuser 84.0, UniAD 83.4, UniVLA 81.7 — [arXiv appendix](https://arxiv.org/html/2510.10274)
- PEFT (Table 3), X-VLA LoRA (9M trainable) vs π0 full fine-tune (3B): LIBERO-Spatial 95.4 vs 96.8, Object 96.6 vs 98.8, Goal 96.0 vs 95.8, Long 84.2 vs 85.2; Simpler-WidowX 54.2 vs 55.7 — [arXiv](https://arxiv.org/html/2510.10274v1). Note that the π0 WidowX baseline here (55.7) differs from π0's 27.8 in Table 2, so the PEFT comparison used a separately trained π0 LoRA/fine-tune.
- Multi-domain vs single-domain fine-tuning (Table 5): LIBERO-Long 98.1 vs 97.6, Simpler-WidowX 93.8 vs 96.0, CALVIN 4.32 vs 4.42 — [arXiv](https://arxiv.org/html/2510.10274v1)
- Released checkpoints in the README report slightly different numbers from the paper. Google Robot is 83.5% VM / 76.4% VA (paper 80.4 / 75.7). The simpler-widowx-peft adapter is 66.7% (paper PEFT 54.2). LIBERO PEFT adapters are 96.2 / 96 / 94.4 / 83.2. The README also notes about a 1% drop after converting to HF format — [GitHub](https://github.com/2toinf/X-VLA)
- LeRobot docs say lerobot/xvla-libero "achieves 93% success rate on LIBERO" — [LeRobot docs](https://huggingface.co/docs/lerobot/xvla). This conflicts with 98.1 for the full fine-tune. 93% matches the paper's PEFT LIBERO number, so the LeRobot doc probably conflates the two. Treat the 93% figure as unverified for the LeRobot checkpoint.
- **Real robots:** three platforms. WidowX uses the BridgeData-finetuned model, 10 trials per task. AgileX is bimanual with wrist cameras. AIRBOT was unseen in pretraining and used 200 demos with PEFT — [arXiv appendix](https://arxiv.org/html/2510.10274). X-VLA is claimed to beat all baselines on five tasks across three embodiments, but per-task rates are only in a figure (Fig. 7) — [arXiv](https://arxiv.org/html/2510.10274v1)
- **Soft-Fold cloth folding** on bimanual AgileX: 1,200 trajectories, about 1.5 min per episode. X-VLA-0.9B claims about 100% success and 33 folds per hour, "comparable to closed-source π0-folding". π0-base fine-tuned and ACT from scratch were lower, but exact numbers are only in figures — [arXiv](https://arxiv.org/html/2510.10274v1). The README and LeRobot say "100% success over 2 hours of continuous cloth folding" — [GitHub](https://github.com/2toinf/X-VLA); [LeRobot docs](https://huggingface.co/docs/lerobot/xvla)
- AgiBot World Challenge @ IROS 2025: 1st place — [GitHub](https://github.com/2toinf/X-VLA)

### Inferences
- The strongest official gains over π0 are on Simpler-WidowX (+68 pts) and RoboTwin-2.0 (+23 to +24 pts). On LIBERO the gain over OpenVLA-OFT is only 1 pt. These are per-benchmark full fine-tunes with 60K steps at batch 128, not zero-shot.
- There is no head-to-head with ACT on simulation, and only the cloth-folding comparison with ACT on real robots. That comparison is a large-data regime (1,200 episodes, ACT for 1M steps).

### Gaps
- Real-robot per-task success rates for X-VLA, π0 and ACT exist only in figures and could not be extracted as numbers.
- RoboCasa: listed as a domain ID ([LeRobot docs](https://huggingface.co/docs/lerobot/xvla)), but I found no RoboCasa result in the extracted tables.
- I found no π0.5 vs X-VLA numbers in any official X-VLA table.

## Q6. Independent evaluations and reproductions

### Takeaway
Third-party evidence is thin but useful. VLA-HWBench (Oct 2026) finds X-VLA the **fastest** of 18 open VLAs on edge hardware: 77 ms per call on Jetson AGX Thor in BF16, vs 191 ms for SmolVLA and 405 ms for π0.5. It does not measure task success. A June 2026 benchmarking-methodology paper partly reproduces X-VLA. It warns that the 95.8% Simpler-WidowX score is "near-solved" and not proof of capability. Under perturbations X-VLA drops sharply: WidowX from 59.7% to 31.3%, and CALVIN average length by 1.03. RoboTwin numbers in later papers vary by protocol.

### Cited Findings
- **VLA-HWBench** (Xu, Tan, Jiang, He / NUS; Wu, Zeng, Heinrich / 0G Labs; arXiv 2610.34717v2, 27 Oct 2026) — [arXiv](https://arxiv.org/pdf/2610.34717)
  - Benchmarks 18 open VLAs on the released LIBERO checkpoints, using each model's own software. Platforms are NVIDIA Jetson AGX Thor and AMD Ryzen AI Max+ PRO 395. It measures latency only, not task success.
  - X-VLA uses the authors' code, 0.88B BF16, 2 views, chunk H = 30, all 30 executed.
  - p50 latency on Jetson Thor: X-VLA 76.7 ms (2.6 ms per action), the fastest of all 19 configurations. SmolVLA (LeRobot 0.6.1, H = 50, 3 views) is 191 ms (3.8 ms per action). π0.5 (LeRobot, H = 50) is 405 ms (8.1 ms per action). GR00T N1.7 is 119 ms. OpenVLA-OFT is 250 ms.
  - On AMD: X-VLA 206 ms, SmolVLA 140 ms, π0.5 781 ms.
  - Jetson stage breakdown for X-VLA: preprocessing 6.0 ms, vision + prefill ~19 ms, action generation 51.7 ms, total about 78 ms.
  - Per-denoising-step cost: 4.9 ms on Jetson (fixed overhead 29 ms), vs 14.5 ms per step for SmolVLA and 14.7 ms for π0.5.
  - Precision matters: X-VLA in FP32 took 646 ms on Jetson. Casting to BF16 gave 76.7 ms (8.42× faster), with max action difference 0.004 (cos sim 0.99999). The paper describes this as "X-VLA's cast from fp32 to bf16", meaning the reference configuration is the BF16 cast.
  - Frame-to-frame latency spread for X-VLA is 3% on Jetson.
- **"What Are We Actually Benchmarking in Robot Manipulation?"** (Jiang, Tan, Wheeler, Sun, Ayalew, Walter; arXiv 2606.04233v1, 2 Jun 2026) — [arXiv](https://arxiv.org/html/2606.04233v1)
  - Simpler-WidowX 95.8% (92/96) is copied from the X-VLA paper. The authors' own local calibration rerun of X-VLA-WidowX gives 59.7% on the WidowX stack task under a shorter step limit.
  - A scripted-demo policy trained in-simulator reached 94.8%. "SimplerEnv does not restrict where training data comes from", so "a high score alone is not evidence of capability". X-VLA's 95.8% is called "the field's reference for a near-solved score".
  - CALVIN ABC→D rerun: X-VLA average length 4.165 (official 4.43). With resampled block poses it fell by 1.03, and 5/5-chain success dropped 25.0 pts.
  - Under a stacked-support change, X-VLA-WidowX dropped from 59.7% to 31.3%.
  - RoboTwin 2.0: "X-VLA's own RoboTwin 2.0 result does not train with 50 clean plus 500 randomized demonstrations per task". The paper uses 72.8% from ABot-M0's protocol-matched run for both Clean and Randomized. Identical values for both are as extracted and should be verified.
- Other later papers cite X-VLA RoboTwin numbers under other settings, such as 65.6 on "RoboTwin 2.0-Plus". The LingBot-VA paper says its X-VLA numbers are adopted from Motus, so they are not independent reruns. **Secondary source only:** this came from a web-search summary and I did not read these papers.
- I found no third-party real-robot evaluation of X-VLA on low-cost arms (SO-100/101, ElRobot-class). A real-world SO-101 benchmark (arXiv 2606.08881) compared π0.5, SmolVLA, Wall-X and ACT, but not X-VLA; SmolVLA averaged 32.5%, slightly below ACT. **Secondary source only:** this came from a search summary — [arXiv 2606.08881](https://arxiv.org/abs/2606.08881)

### Inferences
- The latency evidence clearly favours X-VLA for on-robot deployment: about 2.5× faster than SmolVLA per call on Jetson Thor, with a short H = 30 chunk. This assumes BF16; FP32 is 8× slower.
- The independent CALVIN rerun (4.165 vs 4.43) and the WidowX perturbation results suggest the official simulation numbers are reproducible to within a few percent in nominal settings, but brittle under distribution shift. That is a general problem for these benchmarks, not specific to X-VLA.
- For a hackathon judging X-VLA against SmolVLA and ACT, there is no independent evidence either way on a new low-cost arm with tens of demos. The pretraining also contains no such arm.

### Gaps
- I found no independent reproduction of LIBERO 98.1 or of the real-robot cloth-folding results.
- I found no third-party real-robot head-to-head of X-VLA vs SmolVLA or ACT.
- The other 2026 papers that use X-VLA as a baseline (LingBot-VA, ABot-M0, Motus, TurboVLA, Agentic-VLA) were not read in full.
