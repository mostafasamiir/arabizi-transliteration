"""Load a YAML config on top of configs/base.yaml (INTERFACES.md §9).

Owner: Member 4.

Every model config builds on configs/base.yaml: base is read first, then
the model config is laid on top (the model config wins when both have a key).

One setting, data_dir, says where the data folder is, so the same config runs
locally (data_dir: data) and on Kaggle (data_dir: /kaggle/input/<dataset>).

Usage:
    from src.utils.config import load_config, data_path
    config = load_config("configs/transformer.yaml")
    dev_file = data_path(config, "rows_dev")     # -> Path to rows_dev.parquet
"""

from pathlib import Path

import yaml

# The project root is two folders above this file (src/utils/config.py).
ROOT = Path(__file__).resolve().parents[2]


def read_yaml(path):
    """Read one YAML file into a dict (an empty file gives {})."""
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if data is None:
        data = {}
    return data


def merge(base, override):
    """Return a new dict: base, with every key of override written over it.

    Nested dicts are merged key by key instead of being replaced whole.
    """
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path, data_dir=None):
    """configs/base.yaml + the config at `path`.

    data_dir (optional) replaces the config's data folder, e.g. on Kaggle.
    """
    base_file = ROOT / "configs" / "base.yaml"
    base = {}
    if base_file.is_file():
        base = read_yaml(base_file)

    config = merge(base, read_yaml(path))
    if data_dir is not None:
        config["data_dir"] = str(data_dir)
    return config


def get_data_dir(config):
    """The data folder as an absolute Path (relative paths start at the project root)."""
    folder = Path(config.get("data_dir", "data"))
    if not folder.is_absolute():
        folder = ROOT / folder
    return folder


def data_path(config, name):
    """Full path of a file listed under `paths:` in the config, e.g. "rows_dev"."""
    paths = config.get("paths", {})
    if name not in paths:
        raise KeyError(f"'{name}' is not listed under paths: in the config")
    return get_data_dir(config) / paths[name]
