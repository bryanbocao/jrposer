"""Train HAR, JRE and dataset-specific JRPoser models from local prepared data."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jrposer.cli import main as run_stage
from jrposer.configuration import ROOT, absolute, dataset_root, load_config
from jrposer.data import iter_segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("both", "DIP_IMU", "IMUPoser"), default="both")
    parser.add_argument("--data-root", default="data/dataset_work")
    parser.add_argument("--jrmap-root", default="data/jrmaps")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--tag", required=True, help="unique prefix for all generated run directories")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, help="optional override for each stage")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--max-batches", type=int, default=0, help="smoke test only")
    parser.add_argument("--combo", default="all")
    parser.add_argument("--jitter-weight", type=float, default=0.5)
    args = parser.parse_args()
    config = load_config(args.config)
    config["data_root"] = str(absolute(args.data_root))
    datasets = ("DIP_IMU", "IMUPoser") if args.dataset == "both" else (args.dataset,)
    suffix = {"DIP_IMU": "dipimu", "IMUPoser": "imuposer"}
    if not args.tag or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.tag):
        parser.error("tag must contain letters, digits, underscore or hyphen only")
    tags = [args.tag + "_har", args.tag + "_jre"] + [args.tag + "_pe_" + suffix[name] for name in datasets]
    for tag in tags:
        if (ROOT / "runs" / tag).exists():
            parser.error("run already exists; choose a new tag: " + tag)
    maps = absolute(args.jrmap_root)
    for name in datasets:
        activities = {p.parent.name for p in iter_segments(dataset_root(config, name), "train", config["n_classes"])}
        if not activities:
            parser.error("no prepared training data for " + name)
        for activity in activities:
            if not (maps / ("processed_" + name) / "train/corr/inter_joint" / activity / "jrmap.pt").is_file():
                parser.error("missing HSIC map for {} {}; run tools/prepare_jrmaps.py first".format(name, activity))
    common = ["--config", args.config, "--data-root", args.data_root]
    options = ["--device", args.device, "--pad-short", "--combo", args.combo,
               "--max-batches", str(args.max_batches)]
    for key in ("epochs", "batch_size", "hidden"):
        value = getattr(args, key)
        if value is not None:
            options += ["--" + key.replace("_", "-"), str(value)]
    combined = "DIP_IMU_IMUPoser" if args.dataset == "both" else args.dataset
    har = str(ROOT / "runs" / tags[0] / "best.pth")
    jre = str(ROOT / "runs" / tags[1] / "best.pth")
    stages = [common + ["train", "har", "--dataset", combined, "--run", tags[0]] + options,
              common + ["train", "jre", "--dataset", combined, "--run", tags[1], "--har-model", har,
                        "--jrmap-root", args.jrmap_root] + options]
    for name in datasets:
        stages.append(common + ["train", "pe", "--dataset", name, "--run", args.tag + "_pe_" + suffix[name],
                                "--har-model", har, "--jre-model", jre,
                                "--jitter-weight", str(args.jitter_weight)] + options)
    for command in stages:
        code = run_stage(command)
        if code:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
