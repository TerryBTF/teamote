"""Build a policy observation from a Station snapshot and recorded encoder ranges."""
import asyncio
import io
from pathlib import Path

from PIL import Image
from target.gen_python.protobuf.drivers.inferences import normvla
from target.gen_python.protobuf.drivers.st3215 import st3215
from target.gen_python.protobuf.drivers.usbvideo import usbvideo
from target.gen_python.protobuf.station import drivers, inference


def recorded_ranges(path):
    import pyarrow.parquet as pq

    ranges = set()
    for batch in pq.ParquetFile(Path(path)).iter_batches(columns=["joints"], batch_size=512):
        for joints in batch.column(0).to_pylist():
            ranges.add(tuple((j["range_min"], j["range_max"]) for j in joints))
            if len(ranges) > 1:
                raise ValueError("Recording contains multiple calibration profiles")
    if len(ranges) != 1:
        raise ValueError("Recording has no calibration profile")
    profile = ranges.pop()
    if len(profile) != 8 or any(not (0 <= lo < 4096 and 0 <= hi < 4096 and lo != hi) for lo, hi in profile):
        raise ValueError("Expected eight valid recorded encoder ranges")
    return profile


async def read_entry(client, queue, ptr=None):
    if ptr is None:
        stream = client.read_from_tail(queue, b"\x01", 1, 1, 1)
    else:
        stream = client.read_from_offset(queue, ptr, 1, 1, 1)
    entry = await stream.data.get()
    if entry is None:
        raise RuntimeError(f"No data from {queue}: {stream.err}")
    return entry.Data


class RecordedRangeMismatch(ValueError):
    """Live encoder coordinates cannot be used with this recording."""


def joints_from_ticks(payload, serial, profile):
    buses = st3215.InferenceStateReader(payload).get_buses() or []
    bus = next((b for b in buses if b.get_bus() and b.get_bus().get_serial_number() == serial), None)
    if bus is None:
        raise ValueError(f"Missing follower {serial}")
    motors = sorted(bus.get_motors() or [], key=lambda m: m.get_id())
    if [m.get_id() for m in motors] != list(range(1, 9)):
        raise ValueError("Follower must report M1 through M8")
    joints = []
    readings = []
    outside = []
    for m, (lo, hi) in zip(motors, profile):
        state = bytes(m.get_state())
        if len(state) <= 0x40 or state[0x40]:
            raise ValueError(f"Invalid servo status M{m.get_id()}")
        word = int.from_bytes(state[0x38:0x3a], "little")
        tick = (-word if word & 0x8000 else word) & 4095
        span, offset = (hi-lo) % 4096, (tick-lo) % 4096
        readings.append(f"M{m.get_id()}={tick} [{lo}..{hi}]")
        if offset > span:
            outside.append(f"M{m.get_id()}")
        joints.append(normvla.Joint(range_min=lo, range_max=hi, position=tick,
                                    position_norm=offset/span))
    if outside:
        raise RecordedRangeMismatch("超出采集范围：" + ", ".join(outside) + "\n当前 ticks [采集范围]：" + "; ".join(readings))
    return joints, bus.get_monotonic_stamp_ns()


def camera_image(payload):
    pack = usbvideo.RxEnvelopeReader(payload).get_frames()
    if not pack or not pack.get_frames_data() or not pack.get_stamps():
        raise ValueError("Camera has no image in this snapshot")
    jpeg = bytes(pack.get_frames_data()[-1])
    if not jpeg.startswith(b"\xff\xd8"):
        raise ValueError("Raw preview requires Station USB camera codec jpeg")
    with Image.open(io.BytesIO(jpeg)) as image:
        if image.size != (224, 224):
            buf = io.BytesIO()
            image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR).save(buf, "JPEG", quality=90)
            jpeg = buf.getvalue()
    stamp = pack.get_stamps()[-1].get_monotonic_stamp_ns()
    return normvla.Image(jpeg=jpeg, monotonic_stamp_ns=stamp)


class RawSource:
    def __init__(self, path, bus, slots):
        self.profile = recorded_ranges(path)
        self.bus = bus
        self.slots = slots
        self.camera_names = None

    async def read(self, client, preview_on_mismatch=None):
        snap = inference.InferenceRxReader(await read_entry(client, "inference-states"))
        entries = snap.get_entries() or []
        types = drivers.QueueDataType
        motor = next((e for e in entries if e.get_type() == types.QDT_ST3215_INFERENCE), None)
        cams = sorted((e for e in entries if e.get_type() == types.QDT_USB_VIDEO_FRAMES),
                      key=lambda e: e.get_queue())
        names = [e.get_queue() for e in cams]
        if motor is None or max(self.slots) >= len(cams):
            raise ValueError(f"Station raw snapshot: motor queue={motor is not None}, camera queues={names}; "
                             f"requested camera slots {self.slots}")
        if self.camera_names is None:
            self.camera_names = names
            print(f"Camera slots (sorted queue paths): {names}", flush=True)
        if names != self.camera_names:
            raise ValueError("Camera list changed; check slots again in preview")
        selected = [motor, *(cams[i] for i in self.slots)]
        payloads = await asyncio.gather(*(read_entry(client, e.get_queue(), bytes(e.get_ptr())) for e in selected))
        images = [camera_image(data) for data in payloads[1:]]
        try:
            joints, bus_stamp = joints_from_ticks(payloads[0], self.bus, self.profile)
        except RecordedRangeMismatch:
            if preview_on_mismatch is not None:
                preview_on_mismatch(images)
            raise
        stamp = snap.get_monotonic_stamp_ns()
        if any(abs(stamp-s) > 100_000_000 for s in [bus_stamp, *(im.monotonic_stamp_ns for im in images)]):
            raise ValueError("Raw camera and motor observations exceed Station's 100 ms synchronization window")
        frame = normvla.Frame(joints=joints, images=images, monotonic_stamp_ns=stamp)
        return normvla.FrameReader(memoryview(frame.encode()))
