"""Remote LeRobot policy client for the competition's eight-motor follower."""
import argparse
import asyncio
import io
import logging
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, str(Path(__file__).parent))
from image_resize import resize_image  # noqa: E402  Same resize as scripts/resize_dataset.py
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class

repo = Path(os.environ.get("NORMA_CORE", "~/norma-core")).expanduser()
sys.path[:0] = [str(repo), str(repo / "software/station/shared")]
from station_py import new_station_client, send_commands
from target.gen_python.protobuf.drivers.inferences import normvla
from target.gen_python.protobuf.drivers.st3215 import st3215
from target.gen_python.protobuf.station import commands, drivers

CAMERAS = ("observation.images.wrist", "observation.images.third_person")
BUS = "5B61034577"
STATION_SIZE = 224  # Station's competition config streams 224x224 JPEG views
POLICY_SIZE = STATION_SIZE  # Set from the checkpoint; a 96x96 model gets frames shrunk with the dataset's resize


async def tail(client):
    while True:
        stream = client.read_from_tail("inference/normvla", offset=b"\x01", limit=1, step=1, buf_size=1)
        entry = await stream.data.get()
        if entry is not None:
            return normvla.FrameReader(memoryview(bytes(entry.Data)))
        if stream.err:
            raise RuntimeError(f"Station inference queue: {stream.err}")
        await asyncio.sleep(.1)


async def first_live_stamp(client):
    try:
        first = await asyncio.wait_for(tail(client), 3)
        second = await asyncio.wait_for(newer(client, first.get_monotonic_stamp_ns()), 2)
        return second.get_monotonic_stamp_ns()
    except (TimeoutError, RuntimeError) as exc:
        stream = client.read_from_tail("st3215/inference", offset=b"\x01", limit=1, step=1, buf_size=1)
        try:
            entry = await asyncio.wait_for(stream.data.get(), 1)
        except TimeoutError:
            entry = None
        if entry is not None:
            for bus in st3215.InferenceStateReader(entry.Data).get_buses() or []:
                if bus.get_bus().get_serial_number() == BUS:
                    invalid = sorted(m.get_id() for m in bus.get_motors() or []
                                     if m.get_range_min() == m.get_range_max())
                    if invalid:
                        raise SystemExit(f"Station 从臂 {BUS} 标定范围无效（min=max），电机 {invalid}。"
                                         "请恢复对应标定或在 Station 网页完成标定，再重试预览。")
        raise SystemExit(f"Station 没有新的推理帧。检查 {BUS} 的标定、扭矩和相机；查看 Station 的 Frame stats。") from exc


async def newer(client, stamp, read=tail):
    while True:
        frame = await read(client)
        if frame.get_monotonic_stamp_ns() > stamp:
            return frame
        await asyncio.sleep(.02)


def observation(frame, slots, device, task, preview):
    joints, images = frame.get_joints() or [], frame.get_images() or []
    if len(joints) != 8 or max(slots) >= len(images):
        raise ValueError(f"Station reported {len(joints)} joints and {len(images)} cameras")
    state = torch.tensor([j.get_position_norm() for j in joints])
    if not ((state >= 0) & (state <= 1)).all():
        raise ValueError("Invalid calibrated joint state")
    obs = {"observation.state": state.unsqueeze(0).to(device)}
    if task:
        obs["task"] = [task]
    sheet = Image.new("RGB", (448, 248)) if preview else None
    for i, (key, slot) in enumerate(zip(CAMERAS, slots, strict=True)):
        with Image.open(io.BytesIO(bytes(images[slot].get_jpeg()))) as src:
            rgb = src.convert("RGB")
            if rgb.size != (STATION_SIZE, STATION_SIZE):
                raise ValueError(f"{key}: expected {STATION_SIZE}x{STATION_SIZE}, got {rgb.size}")
            if sheet is not None:
                sheet.paste(rgb, (224*i, 24))
                ImageDraw.Draw(sheet).text((224*i, 3), key.split(".")[-1], fill="white")
            rgb = resize_image(rgb, POLICY_SIZE)
            obs[key] = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).unsqueeze(0).to(device).float().div_(255)
    if sheet is not None:
        tmp = preview.with_name(preview.name + ".tmp")
        sheet.save(tmp, format="JPEG")
        tmp.replace(preview)
    return obs


def motor_targets(frame, goals):
    joints = frame.get_joints() or []
    if len(joints) != 8 or goals.shape != (8,):
        raise ValueError(f"Expected eight normalized goals and eight joints: {goals}")
    # Arm joints: a goal past a calibration endpoint by more than 2% stops the loop.
    # Gripper: overshooting open/closed is harmless at the stop, so clip anything within 15%.
    if not np.all((goals[:7] >= -0.02) & (goals[:7] <= 1.02)) or not -0.15 <= goals[7] <= 1.15:
        raise ValueError(f"Goal outside calibrated range: {goals}")
    # Learned policies can overshoot near a stop. Only tolerate 2% and clamp to the calibrated arc.
    goals = np.clip(goals, 0, 1)
    raw, current, deltas = [], [], []
    for joint, goal in zip(joints, goals, strict=True):
        lo, hi, pos = joint.get_range_min(), joint.get_range_max(), joint.get_position()
        span = (hi - lo) % 4096
        offset = (pos - lo) % 4096
        if max(lo, hi, pos) >= 4096 or span == 0 or offset > span:
            raise ValueError(f"Invalid calibration or position: {lo}, {hi}, {pos}")
        target = round(float(goal) * span)
        raw.append((lo + target) % 4096)
        current.append(pos)
        deltas.append(abs(target - offset))
    return raw, current, deltas


def squeeze_gripper(frame, goals, raw, threshold, extra):
    """Close the gripper fully when the policy asks for 'closed' (goal below threshold).

    The policy's learned 'closed' goal sits a few degrees short of the stop, so the servo holds
    position without pressing and a thin tea bag slips out. Commanding range_min (minus `extra`
    ticks) keeps a position error, so the servo keeps squeezing up to its torque limit.
    """
    if threshold is None or goals[7] >= threshold:
        return raw
    gripper = (frame.get_joints() or [])[7]
    return [*raw[:7], (gripper.get_range_min() - extra) % 4096]


def command_steps(raw, previous):
    """Per-joint change (ticks, shortest way round) between this command and the previous one."""
    return [abs((r - p + 2048) % 4096 - 2048) for r, p in zip(raw, previous, strict=True)]


def check_steps(steps, limit):
    # A policy jump shows here; motor lag does not (it only widens target-vs-position deltas).
    over = [f"M{i}={d}" for i, d in enumerate(steps[:7], start=1) if d > limit]
    if over:
        raise RuntimeError(f"Command step exceeds limit ({', '.join(over)}; arm {limit}); stopped before write")


def check_deltas(deltas, arm_limit, gripper_limit):
    # A grasped object holds the gripper away from its goal, so the gripper has its own limit.
    over = [f"M{i}={d}" for i, d in enumerate(deltas, start=1)
            if d > (gripper_limit if i == 8 else arm_limit)]
    if over:
        raise RuntimeError(f"Delta exceeds limit ({', '.join(over)}; arm {arm_limit}, gripper {gripper_limit}); "
                           "stopped before write")


def sync_write(goals):
    writes = [st3215.ST3215SyncWriteCommand_MotorWrite(motor_id=i, value=g.to_bytes(2, "little"))
              for i, g in enumerate(goals, start=1)]
    sync = st3215.ST3215SyncWriteCommand(address=0x2A, motors=writes)
    body = st3215.Command(target_bus_serial=BUS, sync_write=sync).encode()
    return commands.DriverCommand(type=drivers.StationCommandType.STC_ST3215_COMMAND, body=body)


class DiffusionHistory:
    """DP's n_obs_steps observation window, kept outside the policy so a worker thread can plan from a snapshot."""

    def __init__(self, policy, slots, device, preview):
        self.policy, self.slots, self.device, self.preview = policy, slots, device, preview
        self.n = policy.config.n_obs_steps
        self.reset()

    def reset(self):
        self.states, self.images = [], []

    @torch.inference_mode()
    def observe(self, frame):
        """Main thread, every control tick: add one frame and return the stacked window for planning."""
        obs = self.policy.normalize_inputs(observation(frame, self.slots, self.device, None, self.preview))
        images = torch.stack([obs[k] for k in self.policy.config.image_features], dim=-4)
        if not self.states:  # Like lerobot's populate_queues: repeat the first observation to fill the window.
            self.states, self.images = [obs["observation.state"]] * self.n, [images] * self.n
        else:
            self.states = [*self.states[1:], obs["observation.state"]]
            self.images = [*self.images[1:], images]
        return {"observation.state": torch.stack(self.states, dim=1),
                "observation.images": torch.stack(self.images, dim=1)}

    @torch.inference_mode()
    def predict(self, batch):
        """Worker thread: DiffusionPolicy.predict_action_chunk on a snapshot instead of its queues.

        lerobot keeps n_action_steps (8) of the horizon-step sample. This returns every action from the
        current step on (horizon - n_obs_steps + 1 = 15): the first 8 are identical, and the rest are a
        buffer used only when a new plan arrives late, instead of stopping on an expired chunk.
        """
        model = self.policy.diffusion
        actions = model.conditional_sample(1, global_cond=model._prepare_global_conditioning(batch))
        return self.policy.unnormalize_outputs({"action": actions[:, self.n - 1:]})["action"]


class RollingPlanner:
    """One inference worker, one active plan, and at most one future plan (SmolVLA and DP).

    observe(frame) runs on the event loop every tick and returns the planning input;
    predict(input) runs in a worker thread and returns an (n, 8) action chunk.
    """

    def __init__(self, observe, predict, steps, lead, max_age_ms):
        self.observe = observe
        self.predict = predict
        self.steps = steps
        self.lead = lead
        self.max_age_ns = max_age_ms * 1_000_000
        self.active = None
        self.pending = None
        self.used = 0

    async def action(self, frame):
        stamp = frame.get_monotonic_stamp_ns()
        inputs = self.observe(frame)
        if self.active is None:
            self.active = await asyncio.to_thread(self.predict, inputs)
            self.origin = stamp
            self.first_index = 0
            self.last_index = -1
        elif self.used >= self.steps:
            age = stamp - self.pending_stamp
            if age > self.max_age_ns:
                raise RuntimeError("New plan missed its handoff deadline; stopped before write")
            if not self.pending.done():
                return None  # Hold last target and check again with a fresh observation.
            self.active = self.pending.result()
            self.pending = None
            self.origin = stamp
            self.first_index = age // 100_000_000
            self.last_index = self.first_index - 1
            self.used = 0

        if self.used >= self.steps - self.lead and self.pending is None:
            self.pending_stamp = stamp
            self.pending = asyncio.create_task(asyncio.to_thread(self.predict, inputs))

        index = max(self.last_index + 1, self.first_index + (stamp - self.origin) // 100_000_000)
        if index >= len(self.active):
            raise RuntimeError("Action chunk expired")
        self.last_index = index
        self.used += 1
        return self.active[index:index+1]


async def run(args):
    cfg = PreTrainedConfig.from_pretrained(args.checkpoint)
    if cfg.type not in ("diffusion", "smolvla") or set(cfg.image_features) != set(CAMERAS):
        raise ValueError("Expected competition DP or SmolVLA with wrist and third_person inputs")
    sizes = {tuple(cfg.input_features[k].shape) for k in CAMERAS}
    if len(sizes) != 1 or (shape := sizes.pop())[0] != 3 or shape[1] != shape[2] or shape[1] > STATION_SIZE:
        raise ValueError(f"Expected equal square camera inputs up to {STATION_SIZE}px: {sizes}")
    global POLICY_SIZE
    POLICY_SIZE = shape[1]
    print(f"policy image size {POLICY_SIZE}x{POLICY_SIZE}", flush=True)
    if list(cfg.input_features["observation.state"].shape) != [8] or list(cfg.output_features["action"].shape) != [8]:
        raise ValueError("Checkpoint needs eight-dimensional state and action")
    if cfg.type == "smolvla":
        if not args.task:
            raise ValueError("SmolVLA requires --task")
        cfg.load_vlm_weights = False
    elif args.dp_inference_steps:
        # 100-step DDPM takes over a second per chunk; DDIM reuses the same trained betas in a few steps.
        cfg.noise_scheduler_type = "DDIM"
        cfg.num_inference_steps = args.dp_inference_steps
    cfg.device = args.device
    client = await new_station_client(args.server, logging.getLogger("remote_policy"))
    if args.execute:
        # Every executed run starts from the training start pose, with torque on (Station publishes
        # normvla frames only while the follower has torque).
        from move_home import go_home
        from torque_hold import TORQUE as TORQUE_ENABLE, hold, motors
        state = await motors(client, BUS)
        if not all(state[m][TORQUE_ENABLE] for m in range(1, 9)):
            await hold(client, BUS, verbose=False)
        if args.skip_home:
            print("WARNING: --skip-home, starting from the current pose", flush=True)
        else:
            await go_home(client, BUS, args.home_dataset)
    read = tail
    if args.raw_ticks:
        from raw_station_frame import RawSource, RecordedRangeMismatch
        source = RawSource(args.raw_ticks, BUS, args.camera_slots)
        read = source.read
        def camera_preview(images):
            sheet = Image.new("RGB", (448, 248))
            for i, (key, image) in enumerate(zip(CAMERAS, images, strict=True)):
                with Image.open(io.BytesIO(image.jpeg)) as rgb:
                    sheet.paste(rgb.convert("RGB"), (224*i, 24))
                ImageDraw.Draw(sheet).text((224*i, 3), key.split(".")[-1], fill="white")
            tmp = args.preview_image.with_name(args.preview_image.name + ".tmp")
            sheet.save(tmp, format="JPEG")
            tmp.replace(args.preview_image)

        fallback = camera_preview if args.preview_image and not args.execute else None
        try:
            first = await asyncio.wait_for(source.read(client, fallback), 5)
        except RecordedRangeMismatch as exc:
            if fallback is None:
                raise SystemExit(str(exc)) from None
            print(f"{exc}\n已保存相机预览 {args.preview_image}；跳过策略推理，未发电机命令。")
            return
        stamp = first.get_monotonic_stamp_ns()
        # RawSource returns only the two selected views, in policy order.
        args.camera_slots = (0, 1)
    else:
        stamp = await first_live_stamp(client)
    # Keep Station's asyncio reader and heartbeat running while loading local weights.
    policy = await asyncio.to_thread(
        get_policy_class(cfg.type).from_pretrained, args.checkpoint, config=cfg, strict=True
    )
    policy.eval()
    policy.reset()
    planner = history = None
    if args.steps != 1 and not args.sync:
        if cfg.type == "smolvla":
            horizon = cfg.chunk_size

            def observe(frame):
                return frame  # SmolVLA has no observation history; decode in the worker.

            @torch.inference_mode()
            def chunk_of(frame):
                obs = observation(frame, args.camera_slots, cfg.device, args.task, args.preview_image)
                return policy.predict_action_chunk(obs)
        else:
            horizon = cfg.n_action_steps
            history = DiffusionHistory(policy, args.camera_slots, cfg.device, args.preview_image)
            observe, chunk_of = history.observe, history.predict
        if args.chunk_steps + args.replan_lead > horizon:
            raise ValueError(f"chunk-steps + replan-lead exceeds the {horizon}-action chunk of {cfg.type}")

        def predict(inputs):
            chunk = chunk_of(inputs).cpu().numpy()
            if chunk.ndim != 3 or chunk.shape[0] != 1 or chunk.shape[1] < horizon or chunk.shape[2] != 8:
                raise ValueError(f"Unexpected action chunk: {chunk.shape}")
            return chunk[0]

        planner = RollingPlanner(observe, predict, args.chunk_steps, args.replan_lead, args.max_age_ms)
    # Warm up CUDA kernels before the first timed control cycle; the first call takes several times longer.
    warm = await asyncio.wait_for(newer(client, stamp, read), 2)
    t0 = time.monotonic()
    with torch.inference_mode():
        if planner is None:
            policy.select_action(observation(warm, args.camera_slots, cfg.device, args.task, args.preview_image))
        else:
            planner.predict(planner.observe(warm))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    policy.reset()
    if history is not None:
        history.reset()
    stamp = warm.get_monotonic_stamp_ns()
    print(f"warmup={time.monotonic()-t0:.2f}s", flush=True)
    step = 0
    previous_raw = None  # last command sent; the first command is compared with the current position
    while args.steps == 0 or step < args.steps:
        start = time.monotonic()
        frame = await asyncio.wait_for(newer(client, stamp, read), 2)
        stamp = frame.get_monotonic_stamp_ns()
        if planner is None:
            obs = observation(frame, args.camera_slots, cfg.device, args.task, args.preview_image)
            with torch.inference_mode():
                result = policy.select_action(obs).cpu().numpy()
        else:
            result = await planner.action(frame)
            if result is None:
                continue
        if result.shape != (1, 8):
            raise ValueError(f"Unexpected policy output: {result.shape}")
        print(f"step={step+1} goals={result[0].round(4)}", flush=True)
        latest = frame
        if args.execute:
            latest = await asyncio.wait_for(read(client), 1)
            age_ns = latest.get_monotonic_stamp_ns() - stamp
            if not 0 <= age_ns <= args.max_age_ms*1e6 or time.monotonic()-start > args.max_age_ms/1000:
                raise RuntimeError("Observation expired during inference; stopped before write")
        raw, pos, deltas = motor_targets(latest, result[0])
        raw = squeeze_gripper(latest, result[0], raw, args.gripper_close_below, args.gripper_squeeze_ticks)
        steps = command_steps(raw, previous_raw or pos)
        print(f"current_ticks={pos} target_ticks={raw} deltas={deltas} steps={steps}", flush=True)
        if args.execute:
            check_steps(steps, args.max_step_ticks)
            check_deltas(deltas, args.max_delta_ticks, args.max_gripper_delta_ticks)
            await asyncio.wait_for(send_commands(client, [sync_write(raw)]), 2)
            previous_raw = raw
        step += 1
        await asyncio.sleep(max(0, start + .1 - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="Station host or host:port")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--raw-ticks", type=Path, metavar="RECORDING.parquet", help="Use raw Station motor/camera queues and encoder ranges from this NormaCore recording")
    parser.add_argument("--task")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--camera-slots", nargs=2, type=int, required=True, metavar=("WRIST", "THIRD_PERSON"))
    parser.add_argument("--preview-image", type=Path, help="Write labeled live views to a JPEG")
    parser.add_argument("--execute", action="store_true", help="Send follower goals; default is preview")
    parser.add_argument("--home-dataset", type=Path,
                        default=Path(__file__).resolve().parent.parent / "data/Hackthon-OOD-left-right",
                        help="With --execute: move to this dataset's median start pose before the policy runs")
    parser.add_argument("--skip-home", action="store_true", help="With --execute: do not move to the start pose first")
    parser.add_argument("--steps", type=int, default=1, help="Control cycles; 0 runs until Ctrl-C")
    parser.add_argument("--max-step-ticks", type=int, default=250,
                        help="Arm M1-M7: max change between consecutive commands (teleop data p99.9 = 236)")
    parser.add_argument("--max-delta-ticks", type=int, default=200,
                        help="Arm M1-M7: max target-vs-current position gap; includes motor lag (teleop p99.9 = 523)")
    parser.add_argument("--max-gripper-delta-ticks", type=int, default=4096,
                        help="Limit for gripper M8; default off because grasping holds it far from its goal")
    parser.add_argument("--gripper-close-below", type=float, default=None, metavar="NORM",
                        help="If the policy's gripper goal is below this (e.g. 0.15), command fully closed instead")
    parser.add_argument("--gripper-squeeze-ticks", type=int, default=0,
                        help="With --gripper-close-below: close this many ticks past the calibrated stop (0-80)")
    parser.add_argument("--dp-inference-steps", type=int, default=10,
                        help="DP: DDIM denoising steps (0 keeps the trained 100-step DDPM, ~1.3 s per chunk)")
    parser.add_argument("--max-age-ms", type=int, default=500)
    parser.add_argument("--chunk-steps", type=int, default=5, help="Actions per plan before switching (SmolVLA and DP)")
    parser.add_argument("--replan-lead", type=int, default=3, help="Start planning this many control ticks before handoff")
    parser.add_argument("--sync", action="store_true", help="Use the original synchronous action queue")
    args = parser.parse_args()
    if not 1 <= args.replan_lead < args.chunk_steps:
        parser.error("require 1 <= replan-lead < chunk-steps")
    if min(args.camera_slots) < 0 or len(set(args.camera_slots)) != 2:
        parser.error("camera slots must be distinct nonnegative indices")
    if not 0 <= args.gripper_squeeze_ticks <= 80:
        parser.error("--gripper-squeeze-ticks must be 0..80")
    if args.gripper_close_below is not None and not 0 < args.gripper_close_below < 0.5:
        parser.error("--gripper-close-below must be in (0, 0.5)")
    if args.steps < 0 or args.dp_inference_steps < 0 or min(args.max_step_ticks, args.max_delta_ticks, args.max_gripper_delta_ticks, args.max_age_ms) <= 0:
        parser.error("invalid step count or motion limits")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
