"""Curated segment loading; original sensor conventions, no crossed windows."""
import json
from pathlib import Path

import torch

from .geometry import axis_angle_to_matrix, matrix_to_r6d
from .protocol import JOINTS, window_starts
from .checkpoints import trusted_load


class EmptySegmentError(ValueError):
    pass


def read_tensor(path):
    value = trusted_load(path)
    if not isinstance(value, torch.Tensor):
        raise TypeError("Expected a tensor: {}".format(path))
    return value.float()


def iter_segments(root, split="test", classes=34):
    root = Path(root) / split
    if not root.is_dir():
        raise FileNotFoundError("Missing dataset split: {}".format(root))
    for subject in sorted(root.iterdir()):
        if not subject.is_dir() or not subject.name.startswith(("s_", "p_")):
            continue
        for action in sorted(subject.iterdir()):
            if not action.is_dir():
                continue
            if action.name.startswith("A"):
                if int(action.name[1:]) >= classes:
                    continue
                candidates = sorted(action.iterdir())
            else:
                candidates = [action]
            for segment in candidates:
                if segment.is_dir() and ((segment / "sample.pt").is_file() or all((segment / name).is_file() for name in ("acc.pt", "ori.pt", "pose.pt"))):
                    yield segment


def load_segment(path, dataset):
    path = Path(path)
    if (path / "sample.pt").is_file():
        sample = trusted_load(path / "sample.pt")
        features, target = sample["imu"].float(), sample["pose"].float()
        if features.ndim != 2 or features.shape[1] != 54 or target.shape != (len(features), 144):
            raise ValueError("Expected sample imu[T,54], pose[T,144]: {}".format(path))
        if not len(features):
            raise EmptySegmentError("Empty segment: {}".format(path))
        if sample.get("fps") != 25 or sample.get("dataset") != dataset:
            raise ValueError("Sample dataset/FPS metadata mismatch: {}".format(path))
        if not torch.isfinite(features).all() or not torch.isfinite(target).all():
            raise ValueError("Non-finite release sample")
        return features, target
    acc, rot, pose = [read_tensor(path / name) for name in ("acc.pt", "ori.pt", "pose.pt")]
    if len(acc) != len(rot) or len(acc) != len(pose):
        raise ValueError("Misaligned segment: {}".format(path))
    if not len(pose):
        raise EmptySegmentError("Empty segment: {}".format(path))
    acc, rot, pose = acc.reshape(-1, 24, 3).clamp(-60, 60), rot.reshape(-1, 24, 3, 3), pose.reshape(-1, 24, 3)
    fps = 25 if dataset == "IMUPoser" else 60
    meta = path / "segment_meta.json"
    if meta.is_file():
        info = json.loads(meta.read_text())
        fps = next((float(info[k]) for k in ("target_fps", "fps", "processed_fps", "original_fps", "source_fps") if k in info and float(info[k]) > 0), fps)
    if fps < 25:
        raise ValueError("This recipe does not upsample data below 25 fps: {}".format(path))
    if dataset == "IMUPoser":
        acc = (rot.transpose(-1, -2) @ acc.unsqueeze(-1)).squeeze(-1)
    indices = torch.arange(0, len(pose), fps / 25).long()
    features = torch.cat((acc[:, JOINTS].flatten(1), matrix_to_r6d(rot[:, JOINTS]).flatten(1)), -1)[indices]
    target = matrix_to_r6d(axis_angle_to_matrix(pose)).flatten(1)[indices]
    if not torch.isfinite(features).all() or not torch.isfinite(target).all():
        raise ValueError("Non-finite values in selected IMUs / pose: {}".format(path))
    return features, target


def mask_imus(features, selected):
    masked = torch.zeros_like(features)
    for index in selected:
        masked[..., index * 3:index * 3 + 3] = features[..., index * 3:index * 3 + 3]
        masked[..., 18 + index * 6:18 + index * 6 + 6] = features[..., 18 + index * 6:18 + index * 6 + 6]
    return masked


class SegmentWindows(torch.utils.data.Dataset):
    def __init__(self, segments, seq_len=125, pad_short=False):
        self.segments, self.seq_len = segments, seq_len
        self.indexer = [(i, start) for i, segment in enumerate(segments)
                        for start in (window_starts([(0, len(segment["x"]))], seq_len)
                                      or ([0] if pad_short and len(segment["x"]) else []))]
        if not self.indexer:
            raise ValueError("No complete windows >= {} frames".format(seq_len))

    def __len__(self):
        return len(self.indexer)

    def __getitem__(self, index):
        segment_index, start = self.indexer[index]
        segment = self.segments[segment_index]
        features = segment["x"][start:start + self.seq_len]
        pose = segment["pose"][start:start + self.seq_len]
        length = len(features)
        if length < self.seq_len:
            features = torch.nn.functional.pad(features, (0, 0, 0, self.seq_len - length))
            pose = torch.nn.functional.pad(pose, (0, 0, 0, self.seq_len - length))
        result = {"x": features, "pose": pose, "activity": segment["activity"], "length": length}
        if "jrmap" in segment:
            result["jrmap"] = segment["jrmap"]
        return result
