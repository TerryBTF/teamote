"""Copy a local LeRobot v2.1 dataset with every camera image resized to SIZE x SIZE.

States, actions, timestamps, episodes and tasks are copied unchanged. Images are resized with
scripts/image_resize.resize_image, the same function the robot client applies to live
frames, so training and inference see identical pixels.

    python scripts/resize_dataset.py data/Hackthon-OOD-prompt-1 data/Hackthon-OOD-prompt-1-96 --size 96
"""
import argparse
import io
import json
from pathlib import Path
import shutil
import sys

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from image_resize import resize_image  # noqa: E402


def convert_png(data, size):
    with Image.open(io.BytesIO(data)) as im:
        out = io.BytesIO()
        resize_image(im.convert("RGB"), size).save(out, format="PNG")
        return out.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--size", type=int, default=96)
    args = p.parse_args()
    if args.dst.exists():
        raise SystemExit(f"{args.dst} exists; remove it first")
    info = json.loads((args.src / "meta/info.json").read_text())
    if info.get("total_videos"):
        raise SystemExit("Video-backed datasets are not supported; this tool rewrites embedded images")
    cams = [k for k, v in info["features"].items() if v["dtype"] == "image"]
    shutil.copytree(args.src / "meta", args.dst / "meta")
    for cam in cams:
        info["features"][cam]["shape"] = [args.size, args.size, 3]
    (args.dst / "meta/info.json").write_text(json.dumps(info, indent=4))

    files = sorted((args.src / "data").rglob("*.parquet"))
    for n, f in enumerate(files, 1):
        table = pq.read_table(f)
        for cam in cams:
            col = table.column(cam).to_pylist()
            new = [{**c, "bytes": convert_png(c["bytes"], args.size)} for c in col]
            idx = table.schema.get_field_index(cam)
            table = table.set_column(idx, table.schema.field(idx), pa.array(new, type=table.schema.field(idx).type))
        out = args.dst / f.relative_to(args.src)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out)
        print(f"\r{n}/{len(files)} {f.name}", end="", flush=True)
    print(f"\nWrote {args.dst} ({len(files)} episodes, cameras {cams} at {args.size}x{args.size})")


if __name__ == "__main__":
    main()
