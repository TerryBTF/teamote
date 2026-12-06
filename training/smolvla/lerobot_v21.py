"""Local LeRobotDataset v2.1 reader for the training loops."""
from bisect import bisect_right
from collections import OrderedDict
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset


def _records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


class LeRobotV21Dataset(Dataset):
    def __init__(self, root: Path, chunk_size: int = 50):
        self.root = Path(root)
        self.chunk_size = chunk_size
        meta = self.root / "meta"
        self.info = json.loads((meta / "info.json").read_text())
        if self.info["codebase_version"] != "v2.1":
            raise ValueError(f"Expected LeRobot v2.1 in {meta / 'info.json'}")
        features = self.info["features"]
        self.image_keys = tuple(k for k, f in features.items() if f["dtype"] in ("image", "video"))
        if not self.image_keys:
            raise ValueError("Both training policies require at least one camera")
        self.tasks = {r["task_index"]: r["task"] for r in _records(meta / "tasks.jsonl")}
        self.episodes = []
        self.ends = []
        states, actions, tasks = [], [], []
        self._captures = OrderedDict()
        self._image_group = None
        for record in _records(meta / "episodes.jsonl"):
            ep = record["episode_index"]
            path = self._path("data_path", ep)
            table = pq.read_table(path, columns=["episode_index", "frame_index", "task_index", "observation.state", "action"])
            n = len(table)
            if (n != record["length"] or n == 0 or
                    not np.all(table["episode_index"].to_numpy() == ep) or
                    not np.array_equal(table["frame_index"].to_numpy(), np.arange(n))):
                raise ValueError(f"Invalid frame order or episode length in {path}")
            for key, parts in (("observation.state", states), ("action", actions)):
                values = np.asarray(table[key].to_pylist(), dtype=np.float32)
                if values.shape != (n, *features[key]["shape"]) or values.ndim != 2:
                    raise ValueError(f"Expected vector feature {key} matching meta/info.json in {path}")
                parts.append(values)
            tasks.extend(self.tasks[i] for i in table["task_index"].to_pylist())
            self.episodes.append(ep)
            self.ends.append((self.ends[-1] if self.ends else 0) + n)
        if not self.ends or self.ends[-1] < 2:
            raise ValueError("Training requires at least two frames to compute normalization stats")
        self._state = np.concatenate(states)
        self._action = np.concatenate(actions)
        self._tasks = tasks
        self.total_episodes = len(self.ends)

    def _path(self, template, ep, **extra):
        return self.root / self.info[template].format(
            episode_index=ep, episode_chunk=ep // self.info["chunks_size"], **extra
        )

    def _video(self, ep, key, frame):
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("MP4 datasets need OpenCV. Use uv run --with opencv-python-headless.") from exc
        path = self._path("video_path", ep, video_key=key)
        cap = self._captures.pop(path, None)
        if cap is None:
            if len(self._captures) >= 4:
                self._captures.popitem(last=False)[1].release()
            cap = cv2.VideoCapture(str(path))
        self._captures[path] = cap
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame and not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
            raise ValueError(f"Cannot seek to frame {frame} in {path}")
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Cannot decode frame {frame} in {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def _still_images(self, ep, frame, keys):
        path = self._path("data_path", ep)
        cached = self._image_group
        if cached is None or cached[0] != ep or not cached[1] <= frame < cached[1] + len(cached[2]):
            with pq.ParquetFile(path) as reader:
                start = 0
                for group in range(reader.num_row_groups):
                    size = reader.metadata.row_group(group).num_rows
                    if frame < start + size:
                        cached = self._image_group = (ep, start, reader.read_row_group(group, columns=keys))
                        break
                    start += size
        for key in keys:
            cell = cached[2][key][frame - cached[1]].as_py()
            source = io.BytesIO(cell["bytes"]) if cell.get("bytes") is not None else self.root / cell["path"]
            with Image.open(source) as image:
                yield key, np.array(image.convert("RGB"))

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        episode = bisect_right(self.ends, idx)
        ep = self.episodes[episode]
        end = self.ends[episode]
        frame = idx - (self.ends[episode - 1] if episode else 0)
        rows = idx + np.arange(self.chunk_size)
        sample = {
            "observation.state": torch.from_numpy(self._state[idx]),
            "action": torch.from_numpy(self._action[np.minimum(rows, end - 1)]),
            "action_is_pad": torch.from_numpy(rows >= end),
            "task": self._tasks[idx],
        }
        still_keys = [k for k in self.image_keys if self.info["features"][k]["dtype"] == "image"]
        images = dict(self._still_images(ep, frame, still_keys)) if still_keys else {}
        for key in self.image_keys:
            image = images[key] if key in images else self._video(ep, key, frame)
            sample[key] = torch.from_numpy(image).permute(2, 0, 1).float().div_(255)
        return sample
