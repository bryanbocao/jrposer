"""Portable configuration and explicit inputs, independent of PyTorch."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("DIP_IMU", "IMUPoser", "DIP_IMU_ALL")
ARCHITECTURES = ("Mamba", "BiLSTM")
MODULE_MODES = ("pose", "act_pose", "jrmap_pose", "act_jrmap_pose")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def absolute(path):
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_config(path="configs/default.json"):
    config = json.loads(absolute(path).read_text())
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported configuration schema")
    if config["n_classes"] not in (32, 34):
        raise ValueError("Only the documented 32/34 activity vocabularies are supported")
    if config["seq_len"] < 125 or config["target_fps"] != 25:
        raise ValueError("This snapshot expects windows >=125 frames at 25 fps")
    if config.get("segment_safe_windows") is not True:
        raise ValueError("The clean recipe only supports segment-safe windows")
    if config.get("frame_agg_mode") != "window_weighted" or config.get("jitter_mode") != "window":
        raise ValueError("This minimal evaluator supports window_weighted / window jitter only")
    for name in ("batch_size", "har_epochs", "jre_epochs", "pe_epochs"):
        if not isinstance(config[name], int) or config[name] <= 0:
            raise ValueError("{} must be a positive integer".format(name))
    if config["lr"] <= 0:
        raise ValueError("lr must be positive")
    if config.get("hidden", 512) <= 0 or config.get("layers", 2) <= 0:
        raise ValueError("hidden and layers must be positive")
    for name in ("jre_pretrain_activation", "jre_pose_activation"):
        if config[name] not in ("relu", "sigmoid"):
            raise ValueError("Unsupported JRE activation")
    config["data_root"] = str(absolute(os.environ.get("JRPOSER_DATA_ROOT", config["data_root"])))
    config["smpl_file"] = str(absolute(os.environ.get("JRPOSER_SMPL_FILE", config["smpl_file"])))
    return config


def dataset_root(config, dataset):
    if dataset not in DATASETS:
        raise ValueError("Unknown dataset: {}".format(dataset))
    root = Path(config["data_root"])
    name = "processed_" + dataset
    if root.name == name:
        return root
    if (root / name).is_dir():
        return root / name
    wrapper = {"DIP_IMU": "DIP_IMU_A", "IMUPoser": "IMUPoser_A"}.get(dataset)
    if wrapper and (root / wrapper / name).is_dir():
        return root / wrapper / name
    return root / name


def require_checkpoint(value):
    if not value:
        raise ValueError("Provide the exact checkpoint path; automatic latest-file selection is disabled")
    path = absolute(value)
    if not path.is_file():
        raise FileNotFoundError("Checkpoint not found: {}".format(path))
    return str(path)


def safe_run_dir(tag):
    if not tag or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in tag):
        raise ValueError("Run names may contain letters, digits, underscore and hyphen only")
    path = ROOT / "runs" / tag
    path.mkdir(parents=True, exist_ok=False)
    return path
