"""Standalone train-only, activity-wise HSIC JRMap preparation.

Uses SO(3) chordal means, geodesic angular deviations and median-bandwidth RBF
kernels. Targets are nonnegative unbiased HSIC estimates; no sigmoid or softmax
is applied. This is an explicit retraining recipe, not historical-map parity.
"""
import argparse
import hashlib
import inspect
import json
from collections import defaultdict
from pathlib import Path

import torch

JOINTS = [0, 1, 2, 15, 20, 21]
SENSOR_NAMES = ["Pelvis", "LeftHip", "RightHip", "Head", "LeftWrist", "RightWrist"]


def load_tensor(path):
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = True
    tensor = torch.load(path, **options)
    if not isinstance(tensor, torch.Tensor):
        raise ValueError("Expected a tensor: " + str(path))
    return tensor


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hsic_map(rotations, return_raw=False):
    """Six-by-six unbiased HSIC; negative finite-sample estimates clipped in targets."""
    if rotations.ndim != 4 or tuple(rotations.shape[1:]) != (6, 3, 3):
        raise ValueError("Expected rotations[N,6,3,3]")
    n = len(rotations)
    if n < 4 or not torch.isfinite(rotations).all():
        raise ValueError("HSIC needs at least four finite frames per activity")
    rotations = rotations.double().cpu()
    u, _, vh = torch.linalg.svd(rotations.mean(0))
    correction = torch.ones(6, 3, dtype=torch.float64)
    correction[:, -1] = torch.det(u @ vh)
    means = (u * correction[:, None, :]) @ vh
    relative = means.transpose(-1, -2).unsqueeze(0) @ rotations
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    angles = cosine.acos()
    kernels = []
    for values in angles.unbind(-1):
        distance = (values[:, None] - values[None, :]).abs()
        positive = distance[distance > 0]
        sigma = positive.median() if positive.numel() else distance.new_tensor(1)
        kernel = torch.exp(-0.5 * (distance / sigma.clamp_min(1e-12)).square())
        kernel.fill_diagonal_(0)
        kernels.append(kernel)
    stacked = torch.stack(kernels)
    flat = stacked.flatten(1)
    row_sums = stacked.sum(-1)
    totals = row_sums.sum(-1)
    raw = (flat @ flat.T + torch.outer(totals, totals) / ((n - 1) * (n - 2))
           - 2 * (row_sums @ row_sums.T) / (n - 2)) / (n * (n - 3))
    raw = ((raw + raw.T) / 2).float()
    target = raw.clamp_min(0)
    return (target, raw) if return_raw else target


def training_segments(root, classes):
    found = defaultdict(list)
    for path in sorted((root / "train").glob("*_*/A*/F*/vrot.pt")):
        activity = path.parent.parent.name
        if not activity[1:].isdigit() or int(activity[1:]) >= classes:
            continue
        metadata_path = path.parent / "segment_meta.json"
        if not metadata_path.is_file():
            raise ValueError("Missing FPS metadata; use tools/prepare_datasets.py: " + str(path.parent))
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("target_fps") != 25:
            raise ValueError("Expected locally prepared 25 fps rotations")
        rotations = load_tensor(path)
        if rotations.ndim != 4 or tuple(rotations.shape[1:]) != (24, 3, 3):
            raise ValueError("Expected vrot[T,24,3,3]: " + str(path))
        if not len(rotations) or not torch.isfinite(rotations).all():
            raise ValueError("Empty or nonfinite rotations: " + str(path))
        found[activity].append((path, len(rotations)))
    if not found:
        raise ValueError("No annotated training rotations found: " + str(root))
    return found


def sample_rotations(segments, max_frames):
    total = sum(n for _, n in segments)
    used = min(total, max_frames)
    positions = torch.linspace(0, total - 1, used).long()
    samples, offset, sources = [], 0, []
    for path, length in segments:
        before = file_hash(path)
        rotations = load_tensor(path)
        selected = positions[(positions >= offset) & (positions < offset + length)] - offset
        if len(selected):
            samples.append(rotations[selected][:, JOINTS].float())
        after = file_hash(path)
        if before != after:
            raise ValueError("Training input changed during HSIC preparation")
        sources.append({"path": str(path), "frames": length, "sha256": before})
        offset += length
    return torch.cat(samples), total, sources


def prepare(data_root, dataset, output, max_frames=2048, classes=32):
    data_root = Path(data_root).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError("Choose a NEW output directory: " + str(output))
    if output == data_root or data_root in output.parents:
        raise ValueError("Keep JRMaps separate from input data")
    if max_frames < 4:
        raise ValueError("max_frames must be at least four")
    names = ("DIP_IMU", "IMUPoser") if dataset == "both" else (dataset,)
    inventories = {name: training_segments(data_root / ("processed_" + name), classes) for name in names}
    output.mkdir(parents=True, exist_ok=False)
    results = []
    try:
        for name, activities in inventories.items():
            for activity, paths in sorted(activities.items()):
                rotations, available, sources = sample_rotations(paths, max_frames)
                scores, raw = hsic_map(rotations, return_raw=True)
                folder = output / ("processed_" + name) / "train/corr/inter_joint" / activity
                folder.mkdir(parents=True)
                torch.save(scores, folder / "jrmap.pt")
                torch.save(raw, folder / "jrmap_unclipped.pt")
                metadata = {"dataset": name, "activity": activity, "split": "train",
                            "method": "unbiased RBF HSIC on geodesic angular deviations from chordal means",
                            "bandwidth": "median strictly positive pairwise angular distance, per joint",
                            "sampling": "deterministic uniform indices across sorted training segments",
                            "source_frames": available, "used_frames": len(rotations), "joints": JOINTS,
                            "sensor_names": SENSOR_NAMES, "target_postprocess": "clamp negative estimates to zero; no sigmoid/softmax",
                            "sources": [dict(s, path=str(Path(s["path"]).relative_to(data_root))) for s in sources]}
                (folder / "jrmap.json").write_text(json.dumps(metadata, indent=2) + "\n")
                results.append({"dataset": name, "activity": activity, "frames": len(rotations)})
                print("{} {}: {} / {} training frames".format(name, activity, len(rotations), available), flush=True)
        (output / "manifest.json").write_text(json.dumps({"status": "complete", "split": "train", "maps": results}, indent=2) + "\n")
    except Exception as error:
        (output / "FAILED.json").write_text(json.dumps({"error": str(error)}, indent=2) + "\n")
        raise
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/dataset_work"))
    parser.add_argument("--dataset", choices=("DIP_IMU", "IMUPoser", "both"), default="both")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=2048)
    parser.add_argument("--classes", type=int, choices=(32, 34), default=32)
    args = parser.parse_args()
    prepare(args.data_root, args.dataset, args.output, args.max_frames, args.classes)


if __name__ == "__main__":
    main()
