"""Window-weighted evaluation: all 24 selected layouts, all nine metrics."""
import csv
import json
from pathlib import Path

import torch

from .configuration import dataset_root
from .data import EmptySegmentError, iter_segments, load_segment, mask_imus
from .geometry import BodyModel
from .metrics import METRICS, Moments, UNITS, frame_metrics, window_jitter
from .models import load_model
from .protocol import SPARSE_COMBOS


@torch.no_grad()
def evaluate(config, args, run_dir, device):
    model, meta = load_model(args.checkpoint, device, args.jre_activation)
    if meta.get("evaluation_dataset", args.dataset) != args.dataset:
        raise ValueError("This release checkpoint is registered for a different dataset")
    if getattr(args, "config", None) and meta["classes"] != config["n_classes"]:
        raise ValueError("Choose the config matching checkpoint classes={}".format(meta["classes"]))
    config["n_classes"] = meta["classes"]
    config["inference_classes_source"] = "checkpoint"
    if meta.get("mode", args.mode) != args.mode:
        raise ValueError("Requested module mode does not match the exported checkpoint")
    body = BodyModel(config["smpl_file"], device)
    combos = SPARSE_COMBOS if args.combo == "all" else {args.combo: SPARSE_COMBOS[args.combo]}
    accumulators = {}
    count = 0
    skipped = []
    for path in iter_segments(dataset_root(config, args.dataset), "test", model.classes):
        try:
            x, target = load_segment(path, args.dataset)
        except EmptySegmentError:
            if not getattr(args, "skip_empty", False):
                raise
            relative = str(path.relative_to(dataset_root(config, args.dataset)))
            skipped.append(relative)
            print("[eval] skipped empty segment {}".format(relative), flush=True)
            continue
        action = path.parent.name if path.parent.name.startswith("A") else "NOACT"
        length = len(x)
        starts = list(range(max(1, length - config["seq_len"] + 1)))
        if getattr(args, "max_windows", 0):
            starts = starts[:args.max_windows]
        for offset in range(0, len(starts), args.batch_size):
            selected = starts[offset:offset + args.batch_size]
            xs, ys = [], []
            for start in selected:
                real_x, real_y = x[start:start + config["seq_len"]], target[start:start + config["seq_len"]]
                padding = config["seq_len"] - len(real_x)
                xs.append(torch.cat((real_x, torch.zeros(padding, 54))))
                ys.append(torch.cat((real_y, torch.zeros(padding, 144))))
            xb, yb = torch.stack(xs).to(device), torch.stack(ys).to(device)
            for combo, sensors in combos.items():
                lengths = torch.tensor([min(length - start, config["seq_len"]) for start in selected], device=device)
                pred = model(mask_imus(xb, sensors), args.mode, lengths)
                flat_p, flat_t = pred[:, :min(length, config["seq_len"])].reshape(-1, 144), yb[:, :min(length, config["seq_len"])].reshape(-1, 144)
                values = {name: [] for name in METRICS if name != "Jitter"}
                for left in range(0, len(flat_p), args.mesh_batch_size):
                    batch_values = frame_metrics(body, flat_p[left:left + args.mesh_batch_size], flat_t[left:left + args.mesh_batch_size])
                    for name, value in batch_values.items():
                        values[name].append(value)
                values = {name: torch.cat(value) for name, value in values.items()}
                values["Jitter"] = window_jitter(body, pred, lengths=lengths)
                for group in (("overall", "ALL", "ALL"), ("activity", action, "ALL"), ("combo", "ALL", combo)):
                    stats = accumulators.setdefault(group, {name: Moments() for name in METRICS})
                    for name, value in values.items():
                        stats[name].update(value)
        count += 1
        print("[eval] {} ({} frames)".format(path.relative_to(dataset_root(config, args.dataset)), length), flush=True)
        if args.max_segments and count >= args.max_segments:
            break
    if not count:
        raise ValueError("No test segments were evaluated")
    rows = []
    for (scope, activity, combo), stats in sorted(accumulators.items()):
        row = {"dataset": args.dataset, "scope": scope, "activity": activity, "combo": combo}
        for name, values in stats.items():
            for statistic, value in values.summary().items():
                row[name + "_" + statistic] = value
        rows.append(row)
    with (run_dir / "metrics.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)
    result = {"checkpoint": meta, "units": UNITS, "segments": count, "rows": rows,
              "aggregation": "window_weighted", "jitter": "window_valid_frames_only", "root_aligned_definition": "GT root orientation before FK, then pelvis translation alignment",
              "partial": bool(args.max_segments or skipped or getattr(args, "max_windows", 0)),
              "max_windows_per_segment": getattr(args, "max_windows", 0),
              "skipped_empty_segments": skipped, "seq_len": config["seq_len"]}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return {"metrics": str(run_dir / "metrics.tsv"), "segments": count, "partial": result["partial"], "skipped_empty_segments": skipped}
