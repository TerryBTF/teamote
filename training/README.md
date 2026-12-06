# SmolVLA and Diffusion Policy training

First edit [train.yaml](train.yaml): set `common.dataset_root` to the root of a LeRobot v2.1 dataset (the folder
that contains `meta/info.json`). Shared settings go in `common`, model-specific ones in `smolvla` or `dp`. Run the
commands below from this folder.

```bash
# SmolVLA fine-tuning. Needs CUDA; the first run downloads the base weights from Hugging Face.
uv run --with opencv-python-headless python scripts/train.py

# Diffusion Policy from scratch. Uses CUDA if available, otherwise the CPU.
uv run --with opencv-python-headless python scripts/train_dp.py
```

`--config /path/to/experiment.yaml` loads another config. Command-line flags win over the YAML: `--batch-size 4`,
for example, overrides the batch size.

Both policies share the data loading, normalisation and statistics modules. OpenCV decodes the MP4 videos; leave out
`--with opencv-python-headless` if all images are embedded in the Parquet files. The final weights and normalisation
statistics are saved under `final/` in the chosen output folder.

The training package is adapted from NormaCore's `smolvla_py` and adds the Diffusion Policy and the LeRobot v2.1
reader we used at the hackathon. The upstream license is in [LICENSE.md](LICENSE.md).
