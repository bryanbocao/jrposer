"""Small, discoverable interface: doctor, predict, evaluate, train."""
import argparse
import contextlib
import datetime
import importlib.util
import json
import sys
from pathlib import Path

from .configuration import (ROOT, ARCHITECTURES, DATASETS, MODULE_MODES, absolute,
                            dataset_root, file_sha256, load_config, require_checkpoint, safe_run_dir)
from .protocol import SPARSE_COMBOS, TRAIN_COMBOS


def add_paths(parser, default=None):
    for name, help_text in (
        ("config", "JSON config; default configs/default.json"),
        ("data-root", "directory containing the processed dataset folders"),
        ("smpl-file", "licensed SMPL model for evaluation"),
    ):
        parser.add_argument("--" + name, default=default, help=help_text)


def parser():
    root = argparse.ArgumentParser(description="JRPoser local training, prediction and evaluation")
    add_paths(root)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="check environment, data splits, and asset availability")
    for command in ("predict", "evaluate", "train"):
        item = commands.add_parser(command)
        add_paths(item, default=argparse.SUPPRESS)
        item.add_argument("--dataset", choices=DATASETS + (("DIP_IMU_IMUPoser",) if command == "train" else ()), required=True)
        item.add_argument("--run", required=True, help="new run name (existing folders are never overwritten)")
        item.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
        item.add_argument("--mode", choices=MODULE_MODES, default="act_jrmap_pose")
        if command != "predict":
            item.add_argument("--batch-size", type=int, help="default 8 for evaluation, configured batch size for training")
        if command != "train":
            item.add_argument("--model", "--checkpoint", dest="checkpoint", required=True, help="locally trained PE model file")
            item.add_argument("--jre-activation", choices=("relu", "sigmoid"), help="required only for old checkpoints without metadata")
            item.add_argument("--combo", choices=tuple(SPARSE_COMBOS) + (("all",) if command == "evaluate" else ()), default="all" if command == "evaluate" else "lw_rw_h")
        if command == "predict":
            item.add_argument("--sample", help="segment directory; default: first test segment")
        if command == "evaluate":
            item.add_argument("--max-segments", type=int, default=0, help="smoke test only; 0 evaluates all segments")
            item.add_argument("--max-windows", type=int, default=0, help="smoke test only; cap windows per segment")
            item.add_argument("--mesh-batch-size", type=int, default=64, help="independent memory limit for vertex evaluation")
            item.add_argument("--skip-empty", action="store_true", help="skip empty segments and mark the result partial")
        if command == "train":
            item.add_argument("stage", choices=("har", "jre", "pe"))
            item.add_argument("--arch", choices=ARCHITECTURES, default="Mamba")
            item.add_argument("--epochs", type=int)
            item.add_argument("--har-model", "--har-checkpoint", dest="har_checkpoint")
            item.add_argument("--jre-model", "--jre-checkpoint", dest="jre_checkpoint")
            item.add_argument("--hidden", type=int, help="override hidden width for all stages")
            item.add_argument("--layers", type=int, help="number of pose-estimator blocks")
            item.add_argument("--jrmap-root", help="optional separate root of processed_* folders containing training HSIC maps")
            item.add_argument("--combo", choices=tuple(TRAIN_COMBOS) + ("all",), default="all", help="training sensor layout; default uses the source protocol")
            item.add_argument("--pad-short", action="store_true", help="include short segments with masked pose/JRE losses")
            item.add_argument("--jitter-weight", type=float, default=0.5, help="PE only; explicitly use 0 for the no-JL ablation")
            item.add_argument("--max-batches", type=int, default=0, help="smoke test only")
    return root


class Tee:
    def __init__(self, console, file):
        self.console, self.file = console, file

    def write(self, text):
        self.console.write(text); self.file.write(text)

    def flush(self):
        self.console.flush(); self.file.flush()


def doctor(config):
    problems = []
    print("Repository:", ROOT)
    print("Configuration:", config["description"])
    print("Class count:", config["n_classes"])
    for module in ("torch", "numpy"):
        available = importlib.util.find_spec(module) is not None
        print("{}: {}".format(module, "found" if available else "MISSING"))
        if not available:
            problems.append(module)
    for dataset in ("DIP_IMU", "IMUPoser"):
        for split in ("train", "test"):
            path = dataset_root(config, dataset) / split
            print("{} {}: {} ({})".format(dataset, split, "found" if path.is_dir() else "MISSING", path))
            if not path.is_dir():
                problems.append(str(path))
    print("SMPL (evaluation only):", "found" if Path(config["smpl_file"]).is_file() else "not installed")
    if config["jre_pretrain_activation"] != config["jre_pose_activation"]:
        print("WARNING: JRE activation differs between pretraining and pose estimation")
    return not problems


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    try:
        config = load_config(args.config or "configs/default.json")
        for key in ("hidden", "layers"):
            value = getattr(args, key, None)
            if value is not None:
                if value <= 0:
                    raise ValueError(key + " must be positive")
                config[key] = value
        if args.data_root:
            config["data_root"] = str(absolute(args.data_root))
        if args.smpl_file:
            config["smpl_file"] = str(absolute(args.smpl_file))
        if args.command == "doctor":
            return 0 if doctor(config) else 1
        if getattr(args, "batch_size", None) is None:
            args.batch_size = 8 if args.command == "evaluate" else config["batch_size"]
        if args.batch_size <= 0 or getattr(args, "mesh_batch_size", 1) <= 0:
            raise ValueError("Batch sizes must be positive")
        if getattr(args, "epochs", 1) is not None and getattr(args, "epochs", 1) <= 0:
            raise ValueError("epochs must be positive")
        if getattr(args, "max_segments", 0) < 0 or getattr(args, "max_batches", 0) < 0 or getattr(args, "max_windows", 0) < 0:
            raise ValueError("Smoke-test limits cannot be negative")
        if getattr(args, "jitter_weight", 0) < 0:
            raise ValueError("jitter weight cannot be negative")
        inputs = {}
        for key in ("checkpoint", "har_checkpoint", "jre_checkpoint"):
            value = getattr(args, key, None)
            if value:
                path = require_checkpoint(value)
                setattr(args, key, path)
                inputs[key] = {"path": path, "sha256": file_sha256(path)}
        if args.command == "train" and (args.stage == "jre" or (args.stage == "pe" and args.mode != "pose")) and not args.har_checkpoint:
            raise ValueError("Activity/JRE-conditioned training needs --har-model")
        if args.command == "train" and args.stage == "pe" and "jrmap" in args.mode and not args.jre_checkpoint:
            raise ValueError("PE with JRE needs --jre-model")
        if args.command == "train" and args.jrmap_root:
            args.jrmap_root = str(absolute(args.jrmap_root))
        import torch
        device = "cuda:0" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
        run_dir = safe_run_dir(args.run)
        source_digest = {str(p.relative_to(ROOT)): file_sha256(p) for p in sorted((ROOT / "jrposer").glob("*.py"))}
        manifest = {"status": "running", "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "command": vars(args), "config": config, "inputs": inputs, "source_sha256": source_digest,
                    "torch": torch.__version__, "device": device}
        record = run_dir / "run.json"
        try:
            record.write_text(json.dumps(manifest, indent=2) + "\n")
            with (run_dir / "console.log").open("w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                if args.command == "evaluate":
                    from .evaluate import evaluate
                    result = evaluate(config, args, run_dir, device)
                elif args.command == "train":
                    from .train import train
                    result = train(config, args, run_dir, device)
                else:
                    result = predict(config, args, run_dir, device)
            manifest.update(status="succeeded", result=result)
        except BaseException as error:
            manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
            raise
        finally:
            record.write_text(json.dumps(manifest, indent=2) + "\n")
        print("Saved:", run_dir)
        return 0
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        arguments.exit(2, "jrposer: {}\n".format(error))


def predict(config, args, run_dir, device):
    import torch
    from .data import iter_segments, load_segment, mask_imus
    from .geometry import r6d_to_matrix
    from .models import load_model
    model, meta = load_model(args.checkpoint, device, args.jre_activation)
    if meta.get("evaluation_dataset", args.dataset) != args.dataset:
        raise ValueError("This release checkpoint is registered for a different dataset")
    if args.config and meta["classes"] != config["n_classes"]:
        raise ValueError("Config class count differs from checkpoint")
    config["n_classes"] = meta["classes"]
    config["inference_classes_source"] = "checkpoint"
    if meta.get("mode", args.mode) != args.mode:
        raise ValueError("Checkpoint module mode differs from request")
    path = absolute(args.sample) if args.sample else next(iter_segments(dataset_root(config, args.dataset), classes=model.classes), None)
    if path is None:
        raise ValueError("No test samples found")
    x, _ = load_segment(path, args.dataset)
    output = []
    with torch.no_grad():
        for left in range(0, len(x), config["seq_len"]):
            chunk = x[left:left + config["seq_len"]]
            padded = torch.cat((chunk, torch.zeros(config["seq_len"] - len(chunk), 54)))
            value = model(mask_imus(padded[None].to(device), SPARSE_COMBOS[args.combo]), args.mode,
                          torch.tensor([len(chunk)], device=device))
            output.append(value[0, :len(chunk)].cpu())
    pose = torch.cat(output).reshape(-1, 24, 6)
    path_out = run_dir / "predictions.pt"
    torch.save({"pose_r6d": pose, "rotations": r6d_to_matrix(pose), "fps": 25, "source": str(path),
                "combo": args.combo, "checkpoint": meta, "inference": "non-overlapping 125-frame chunks; not the evaluation aggregation"}, path_out)
    return {"predictions": str(path_out), "frames": len(pose)}
