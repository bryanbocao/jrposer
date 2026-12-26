"""Prepare annotated segments from trusted, user-supplied original recordings.

Standalone NumPy/PyTorch preparation; no upstream preprocessing code, motion
data, or SMPL assets are bundled. Original files are read-only. Output must be
a new directory. This is a cleaned preparation recipe, not bitwise historical
experiment reproduction.
"""
import argparse
import collections
import csv
import hashlib
import json
import pickle
import re
from pathlib import Path

import torch


PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
DIP_CHANNELS = [1, 9, 10, 2, 11, 12, 15, 16, 3, 4, 0, 5, 6, 7, 8, 13, 14]
DIP_JOINTS = [0, 1, 2, 3, 4, 5, 7, 8, 13, 14, 15, 16, 17, 18, 19, 20, 21]
IMUPOSER_JOINTS = {"wrist-first": [20, 21, 1, 2, 15], "pocket-first": [1, 2, 15, 20, 21]}
EXPERIMENT_DIP_IDS = set(range(1, 18)) | {25, 26, 27, 28}
NAMES = ("acc.pt", "ori.pt", "pose.pt", "vrot.pt")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_annotations(path, dataset="both", profile="experiment"):
    rows, seen, names = [], set(), {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        for raw in csv.DictReader(stream):
            ds, subject, recording = raw["dataset"], raw["subject"], raw["recording"]
            activity, start, end = int(raw["activity_id"]), int(raw["start"]), int(raw["end"])
            prefix = "s" if ds == "DIP_IMU" else "p"
            if ds not in ("DIP_IMU", "IMUPoser") or not re.fullmatch(prefix + r"_\d{2}", subject):
                raise ValueError("Invalid dataset or subject")
            if not 1 <= int(subject[2:]) <= 10 or not 0 <= activity < 34:
                raise ValueError("Invalid subject/activity ID")
            if not re.fullmatch(r"\d+(?:_[a-zA-Z0-9]+)?\.pkl", recording):
                raise ValueError("Unsafe recording name: " + recording)
            if start < 0 or (end != -1 and end <= start):
                raise ValueError("Invalid frame range: " + str(raw))
            if activity in names and names[activity] != raw["activity"]:
                raise ValueError("Inconsistent activity name")
            names[activity] = raw["activity"]
            key = (ds, subject, recording, activity, start, end)
            if key in seen:
                raise ValueError("Duplicate annotation: " + str(raw))
            seen.add(key)
            if dataset != "both" and ds != dataset:
                continue
            if profile == "experiment" and ds == "DIP_IMU" and activity not in EXPERIMENT_DIP_IDS:
                continue
            rows.append(dict(raw, activity_id=activity, start=start, end=end,
                             split="train" if int(subject[2:]) <= 8 else "test"))
    if not rows:
        raise ValueError("No selected annotations")
    return rows


def find_recording(root, row):
    if root is None:
        raise ValueError("Provide a raw root for " + row["dataset"])
    root = Path(root).expanduser().resolve()
    if row["dataset"] == "DIP_IMU":
        candidates = [root / row["subject"] / row["recording"]]
    else:
        subject = "P" + str(int(row["subject"][2:]))
        number = int(row["recording"].split(".")[0])
        candidates = [p for p in (root / subject).glob("*.pkl")
                      if re.match(r"^\d+\.", p.name) and int(p.name.split(".")[0]) == number]
    candidates = sorted({p.resolve() for p in candidates if p.is_file()})
    if len(candidates) != 1:
        raise ValueError("Expected one raw recording for {}/{}; found {}".format(
            row["subject"], row["recording"], list(map(str, candidates))))
    return candidates[0]


def fill_sensor_nans(value):
    value = value.clone()
    for _ in range(4):
        missing = torch.isnan(value[1:])
        value[1:][missing] = value[:-1][missing]
        missing = torch.isnan(value[:-1])
        value[:-1][missing] = value[1:][missing]
    return value


def load_recording(path, dataset, order):
    # Pickles can execute code: only load trusted originals obtained from providers.
    with Path(path).open("rb") as stream:
        data = pickle.load(stream, encoding="latin1")
    if dataset == "DIP_IMU":
        pose = torch.as_tensor(data["gt"]).float().clone()
        acc = torch.as_tensor(data["imu_acc"]).float()[:, DIP_CHANNELS].clone()
        ori = torch.as_tensor(data["imu_ori"]).float()[:, DIP_CHANNELS].clone()
        joints = DIP_JOINTS
    else:
        pose = torch.as_tensor(data["pose"]).float().clone()
        imu = torch.as_tensor(data["imu"]).float()
        if imu.ndim != 2 or imu.shape[1] != 60:
            raise ValueError("Expected IMUPoser imu[T,60]")
        acc, ori = imu[:, :15].reshape(-1, 5, 3), imu[:, 15:].reshape(-1, 5, 3, 3)
        joints = IMUPOSER_JOINTS[order]
    if pose.ndim != 2 or pose.shape[1] != 72 or len(pose) != len(acc) or len(pose) != len(ori):
        raise ValueError("Misaligned pose/IMU data: " + str(path))
    if tuple(acc.shape[1:]) != (len(joints), 3) or tuple(ori.shape[1:]) != (len(joints), 3, 3):
        raise ValueError("Unexpected sensor shape: " + str(path))
    acc, ori = fill_sensor_nans(acc), fill_sensor_nans(ori)
    if dataset == "DIP_IMU":
        indices = torch.arange(0, len(pose), 60 / 25).long()
        indices = indices[indices < len(pose)]
        pose, acc, ori = pose[indices], acc[indices], ori[indices]
    padded_acc, padded_ori = torch.zeros(len(pose), 24, 3), torch.zeros(len(pose), 24, 3, 3)
    padded_acc[:, joints], padded_ori[:, joints] = acc, ori
    return {"acc.pt": padded_acc, "ori.pt": padded_ori, "pose.pt": pose}


def global_rotations(pose):
    angles = pose.reshape(-1, 24, 3)
    theta2 = (angles * angles).sum(-1)
    theta = theta2.sqrt()
    first = torch.where(theta2 < 1e-8, 1 - theta2 / 6, theta.sin() / theta.clamp_min(1e-12))
    second = torch.where(theta2 < 1e-8, 0.5 - theta2 / 24, (1 - theta.cos()) / theta2.clamp_min(1e-12))
    x, y, z = angles.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 24, 3, 3)
    local = torch.eye(3) + first[..., None, None] * skew + second[..., None, None] * (skew @ skew)
    result = []
    for joint, parent in enumerate(PARENTS):
        result.append(local[:, joint] if parent < 0 else result[parent] @ local[:, joint])
    return torch.stack(result, 1)


def relative_segment(row):
    endpoint = "end" if row["end"] == -1 else row["end"]
    name = "F{}_F{}__src_{}".format(row["start"], endpoint, Path(row["recording"]).stem)
    return Path("processed_" + row["dataset"]) / row["split"] / row["subject"] / ("A{:02d}".format(row["activity_id"])) / name


def make_plan(rows, roots, order, bounds_policy):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["subject"], row["recording"])].append(row)
    plan, errors = [], []
    for key, group in sorted(groups.items()):
        try:
            path = find_recording(roots.get(key[0]), group[0])
            tensors = load_recording(path, key[0], order)
            available = len(tensors["pose.pt"])
            digest = sha256(path)
            for row in group:
                requested = row["end"]
                end = available if requested == -1 else min(requested, available)
                clipped = requested != -1 and requested > available
                if row["start"] >= end:
                    raise ValueError("Interval starts beyond available data: " + str(row))
                if clipped and bounds_policy == "error":
                    raise ValueError("{}:{} exceeds {} frames. Review the annotation or explicitly use --bounds-policy clip.".format(row["start"], requested, available))
                for name, value in tensors.items():
                    if not torch.isfinite(value[row["start"]:end]).all():
                        raise ValueError("Nonfinite selected data in " + name)
                effective = dict(row, requested_end=requested, end=-1 if requested == -1 else end,
                                 frames=end - row["start"], clipped=clipped,
                                 raw_frames_25fps=available, source_sha256=digest, raw_path=str(path))
                effective["segment"] = relative_segment(effective).as_posix()
                plan.append(effective)
        except (ValueError, KeyError, FileNotFoundError) as error:
            errors.append({"recording": "/".join(key), "error": str(error)})
    if errors:
        raise ValueError(json.dumps({"raw_errors": errors}, indent=2))
    return plan


def write_annotations(plan, output):
    grouped = collections.defaultdict(list)
    for row in plan:
        grouped[row["activity_id"]].append(row)
    width = max(map(len, grouped.values()))
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["act_id", "Activity"] + ["file_name", "start_frame_ID", "end_frame_ID"] * width)
        for activity, rows in sorted(grouped.items()):
            values = [activity, rows[0]["activity"]]
            for row in rows:
                values += [row["subject"] + "/" + row["recording"], row["start"], row["end"]]
            writer.writerow(values + [""] * (2 + 3 * width - len(values)))


def prepare(plan, output, annotations, order, profile):
    output = Path(output).expanduser().resolve()
    raw_roots = {Path(row["raw_path"]).parent.parent for row in plan}
    if output.exists():
        raise FileExistsError("Output exists; choose a NEW directory: " + str(output))
    if any(root == output or root in output.parents for root in raw_roots):
        raise ValueError("Output must be outside source recording directories")
    annotations_digest = sha256(annotations)
    output.mkdir(parents=True, exist_ok=False)
    try:
        (output / "annotation_reference.csv").write_bytes(Path(annotations).read_bytes())
        groups = collections.defaultdict(list)
        for row in plan:
            groups[(row["dataset"], row["raw_path"])].append(row)
        manifest = []
        for index, ((dataset, raw), rows) in enumerate(sorted(groups.items())):
            print("[{}/{}] {}/{}".format(index + 1, len(groups), rows[0]["subject"], rows[0]["recording"]), flush=True)
            if sha256(raw) != rows[0]["source_sha256"]:
                raise ValueError("Raw source changed since preflight: " + raw)
            tensors = load_recording(raw, dataset, order)
            for row in rows:
                end = None if row["end"] == -1 else row["end"]
                sample = {name: value[row["start"]:end].clone().contiguous() for name, value in tensors.items()}
                sample["vrot.pt"] = global_rotations(sample["pose.pt"])
                target = output / row["segment"]
                target.mkdir(parents=True, exist_ok=False)
                for name, value in sample.items():
                    if len(value) != row["frames"] or not torch.isfinite(value).all():
                        raise ValueError("Invalid generated segment: " + row["segment"])
                    torch.save(value, target / name)
                metadata = {k: v for k, v in row.items() if k != "raw_path"}
                metadata.update(target_fps=25, coordinate_frame="source global frame; no extra calibration rotation",
                                imuposer_order=order if dataset == "IMUPoser" else None,
                                sensor_nan_fill="up to four forward/backward passes",
                                virtual_rotations="SMPL parent-chain global rotations; no mesh generation")
                (target / "segment_meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
                manifest.append(metadata)
            if sha256(raw) != rows[0]["source_sha256"]:
                raise ValueError("Raw source changed during preparation: " + raw)
        write_annotations(plan, output / "DIP_IMU_IMUPoser_act_Labels_fps_25.csv")
        if sha256(annotations) != annotations_digest:
            raise ValueError("Annotations changed during preparation")
        report = {"status": "complete", "profile": profile, "annotations_sha256": annotations_digest,
                  "motion_data_redistribution_permission": "not granted by this script",
                  "segments": manifest}
        (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Prepared {} segments in {}".format(len(manifest), output))
    except Exception as error:
        (output / "FAILED.json").write_text(json.dumps({"error": str(error)}, indent=2) + "\n")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dip-root", type=Path)
    parser.add_argument("--imuposer-root", type=Path)
    parser.add_argument("--dataset", choices=("both", "DIP_IMU", "IMUPoser"), default="both")
    parser.add_argument("--annotations", type=Path, default=Path(__file__).resolve().parents[1] / "annotations/activity_intervals.csv")
    parser.add_argument("--output", type=Path, default=Path("data/dataset_work"))
    parser.add_argument("--profile", choices=("experiment", "all-annotated"), default="experiment")
    parser.add_argument("--imuposer-order", choices=tuple(IMUPOSER_JOINTS), default="wrist-first",
                        help="original provider order is wrist-first; pocket-first is only for explicitly reordered legacy inputs")
    parser.add_argument("--bounds-policy", choices=("error", "clip"), default="error")
    parser.add_argument("--check-only", action="store_true", help="read-only preflight; create no files")
    args = parser.parse_args()
    rows = read_annotations(args.annotations, args.dataset, args.profile)
    plan = make_plan(rows, {"DIP_IMU": args.dip_root, "IMUPoser": args.imuposer_root}, args.imuposer_order, args.bounds_policy)
    summary = {"segments": len(plan), "profile": args.profile, "check_only": args.check_only,
               "clipped_intervals": [{k: r[k] for k in ("dataset", "subject", "recording", "start", "requested_end", "end")} for r in plan if r["clipped"]]}
    print(json.dumps(summary, indent=2))
    if not args.check_only:
        prepare(plan, args.output, args.annotations, args.imuposer_order, args.profile)


if __name__ == "__main__":
    main()
