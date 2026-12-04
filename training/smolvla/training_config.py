"""Combine the shared YAML, model settings and command-line overrides."""
import argparse
import sys
from pathlib import Path

import yaml


def parse_training_args(parser, model):
    default_config = Path(__file__).resolve().parents[1] / "train.yaml"
    parser.add_argument("--config", type=Path, default=default_config, help="Training YAML file")
    cli = sys.argv[1:]
    if "--help" in cli or "-h" in cli:
        return parser.parse_args(cli)

    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--config", type=Path, default=default_config)
    selector.add_argument("--dataset-root")
    selector.add_argument("--parquets", nargs="+")
    selected, _ = selector.parse_known_args(cli)
    try:
        settings = yaml.safe_load(selected.config.read_text())
    except (OSError, yaml.YAMLError) as exc:
        parser.error(f"{selected.config}: {exc}")
    if not isinstance(settings, dict) or set(settings) - {"common", "smolvla", "dp"}:
        parser.error("Expected YAML sections named common, smolvla or dp")

    options = {}
    for section in ("common", model):
        values = settings.get(section, {})
        if not isinstance(values, dict):
            parser.error(f"YAML section {section} must be a mapping")
        if "dataset_root" in values or "parquets" in values:
            options.pop("dataset_root", None)
            options.pop("parquets", None)
        options.update(values)
    if selected.dataset_root or selected.parquets:
        options.pop("dataset_root", None)
        options.pop("parquets", None)

    arguments = []
    supported = {action.dest for action in parser._actions} - {"help", "config"}
    for key, value in options.items():
        if key not in supported:
            parser.error(f"Unknown {model} setting in {selected.config}: {key}")
        if value is not None:
            arguments.append("--" + key.replace("_", "-"))
            arguments.extend(map(str, value if isinstance(value, list) else [value]))
    return parser.parse_args(arguments + cli)
