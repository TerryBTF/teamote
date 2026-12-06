"""Train a Diffusion Policy from LeRobot v2.1 or NormaCore recordings."""

from __future__ import annotations

import argparse
import math
import time
from functools import partial
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from smolvla.lerobot_v21 import LeRobotV21Dataset
from smolvla.dataset import PickAndPlaceDataset, collate_samples
from smolvla.diffusion_policy import DiffusionPolicy, DiffusionPolicyConfig
from smolvla.training_config import parse_training_args
from smolvla.stats import compute_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-root", type=Path, help="Local LeRobot v2.1 directory containing meta/info.json")
    source.add_argument("--parquets", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/dp"))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a device such as cuda:1")
    parser.add_argument("--horizon", type=int, default=16, help="Number of future action frames")
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--num-cameras", type=int, help="Camera count for legacy --parquets (default 2)")
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--unet-widths", type=int, nargs="+", default=(64, 128, 256))
    args = parse_training_args(parser, "dp")

    for name in ("steps", "batch_size", "save_every", "log_every", "horizon", "lr", "grad_clip"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup_steps < 0 or args.num_workers < 0:
        parser.error("--warmup-steps and --num-workers must be non-negative")
    if args.num_cameras is not None and (args.dataset_root or args.num_cameras < 1):
        parser.error("--num-cameras applies only to --parquets and must be positive")
    return args


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    if args.dataset_root:
        dataset = LeRobotV21Dataset(args.dataset_root, chunk_size=args.horizon)
    else:
        keys = tuple(f"observation.images.cam{i}" for i in range(args.num_cameras or 2))
        dataset = PickAndPlaceDataset(args.parquets, chunk_size=args.horizon, image_keys=keys)
    image_keys = dataset.image_keys
    if len(dataset) < 2:
        raise SystemExit("Training requires at least two Parquet frames to compute normalization stats")

    config = DiffusionPolicyConfig(
        n_joints=dataset._action.shape[1],
        image_keys=image_keys,
        horizon=args.horizon,
        diffusion_steps=args.diffusion_steps,
        image_size=args.image_size,
        widths=tuple(args.unet_widths),
    )
    stats = compute_stats(dataset._state, dataset._action)
    policy = DiffusionPolicy(config, stats).to(device)
    policy.train()
    ema = AveragedModel(policy, multi_avg_fn=get_ema_multi_avg_fn(0.995))

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=partial(collate_samples, image_keys=image_keys),
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = min(args.warmup_steps, args.steps // 10)

    def lr_scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min((step - warmup) / max(args.steps - warmup - 1, 1), 1.0)
        return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    n_params = sum(parameter.numel() for parameter in policy.parameters())
    print(
        f"device={device} episodes={dataset.total_episodes} frames={len(dataset)} "
        f"state_dim={dataset._state.shape[1]} action_dim={dataset._action.shape[1]} cameras={len(image_keys)} horizon={args.horizon} params={n_params:,}",
        flush=True,
    )

    step = 0
    running_loss = 0.0
    logged_steps = 0
    start = time.monotonic()
    while step < args.steps:
        for raw_batch in loader:
            batch = {
                key: value.to(device, non_blocking=device.type == "cuda")
                for key, value in raw_batch.items()
                if key != "task"
            }
            optimizer.zero_grad(set_to_none=True)
            loss = policy(batch)
            batch_loss = loss.item()
            if not math.isfinite(batch_loss):
                raise RuntimeError(f"Non-finite diffusion loss at step {step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            ema.update_parameters(policy)
            scheduler.step()

            step += 1
            running_loss += batch_loss
            logged_steps += 1
            if step % args.log_every == 0 or step == args.steps:
                elapsed = time.monotonic() - start
                print(
                    f"step {step:>6}/{args.steps}  loss {running_loss / logged_steps:.4f}  "
                    f"lr {scheduler.get_last_lr()[0]:.2e}  ({step / elapsed:.2f} step/s)",
                    flush=True,
                )
                running_loss, logged_steps = 0.0, 0
            if step % args.save_every == 0:
                checkpoint = args.output / f"step-{step:06d}"
                ema.module.save_pretrained(checkpoint)
                print(f"[save] {checkpoint}", flush=True)
            if step == args.steps:
                break

    final = args.output / "final"
    ema.module.save_pretrained(final)
    print(f"Final EMA checkpoint: {final}", flush=True)


if __name__ == "__main__":
    main()
