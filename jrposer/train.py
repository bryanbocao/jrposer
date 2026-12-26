"""Three-stage, segment-safe retraining with frozen upstream modules."""
import random

import torch
import torch.nn.functional as F

from .checkpoints import save_checkpoint, trusted_load
from .configuration import dataset_root
from .data import SegmentWindows, iter_segments, load_segment, mask_imus
from .models import HAR, JRE, JRPoser
from .protocol import TRAIN_COMBOS


def third_difference(values):
    return values[:, 3:] - 3 * values[:, 2:-1] + 3 * values[:, 1:-2] - values[:, :-3]


def train(config, args, run_dir, device):
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    classes = config["n_classes"]
    hidden, layers = config.get("hidden", 512), config.get("layers", 2)
    har = HAR(classes, hidden=hidden)
    if args.stage != "har" and args.har_checkpoint:
        har.load_state_dict(trusted_load(args.har_checkpoint)["model"], strict=True)
        for parameter in har.parameters():
            parameter.requires_grad_(False)
    if args.stage == "har":
        model = har
    elif args.stage == "jre":
        model = JRE(har, classes, hidden=hidden, activation=config["jre_pretrain_activation"])
    else:
        model = JRPoser(classes, hidden=hidden, layers=layers, architecture=args.arch, jre_activation=config["jre_pose_activation"])
        model.act_classifier.load_state_dict(har.state_dict(), strict=True)
        if "jrmap" in args.mode:
            model.jrmap_estimator.load_state_dict(trusted_load(args.jre_checkpoint)["model"], strict=True)
            # An explicit HAR input is authoritative over the nested JRE copy.
            model.act_classifier.load_state_dict(har.state_dict(), strict=True)
        for parameter in model.act_classifier.parameters():
            parameter.requires_grad_(False)
        for parameter in model.jrmap_estimator.parameters():
            parameter.requires_grad_(False)
    model.to(device)
    segments = []
    names = ("DIP_IMU", "IMUPoser") if args.dataset == "DIP_IMU_IMUPoser" else (args.dataset,)
    map_config = dict(config, data_root=args.jrmap_root) if getattr(args, "jrmap_root", None) else config
    for name in names:
        root = dataset_root(config, name)
        for path in iter_segments(root, "train", classes):
            activity = int(path.parent.name[1:]) if path.parent.name.startswith("A") else -1
            if activity < 0 and args.stage != "pe":
                raise ValueError("HAR/JRE require activity-annotated data, not DIP_IMU_ALL")
            x, pose = load_segment(path, name)
            segment = {"x": x, "pose": pose, "activity": activity}
            if args.stage == "jre":
                raw = None
                if (path / "sample.pt").is_file():
                    raw = trusted_load(path / "sample.pt").get("jrmap")
                if raw is None:
                    joint_set = "imuposer_6" if name == "IMUPoser" else "dipimu_6"
                    folder = dataset_root(map_config, name) / "train" / "corr" / "inter_joint" / path.parent.name
                    map_path = folder / ("hsci_inter_j_" + joint_set + "_v4.pt")
                    if not map_path.is_file():
                        map_path = folder / "jrmap.pt"
                    if not map_path.is_file():
                        raise FileNotFoundError("Missing HSIC target: {}. Run tools/prepare_jrmaps.py or provide --jrmap-root.".format(map_path))
                    raw = trusted_load(map_path)
                if not isinstance(raw, torch.Tensor) or raw.shape != (6, 6) or not torch.isfinite(raw).all():
                    raise ValueError("Expected a finite 6x6 HSIC training target")
                segment["jrmap"] = raw.float().reshape(36).clamp_min(0)
            segments.append(segment)
    pad_short = getattr(args, "pad_short", False)
    data = SegmentWindows(segments, config["seq_len"], pad_short=pad_short)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=config["lr"], weight_decay=1e-5)
    best, history = float("inf"), []
    epochs = args.epochs or config[{"har": "har_epochs", "jre": "jre_epochs", "pe": "pe_epochs"}[args.stage]]
    metadata = {"stage": args.stage, "classes": classes, "dataset": args.dataset,
                "mode": args.mode, "architecture": args.arch,
                "jre_activation": config["jre_pose_activation"] if args.stage == "pe" else config["jre_pretrain_activation"],
                "jitter_weight": args.jitter_weight if args.stage == "pe" else 0.0, "selection": "minimum training objective",
                "recipe": "clean segment-safe retraining; not an exact paper-run claim",
                "hidden": hidden, "layers": layers, "jre_loss": config.get("jre_loss", "mse")}
    combo = getattr(args, "combo", "all")
    metadata["training_combo"] = combo
    metadata["pad_short"] = pad_short
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for index, batch in enumerate(loader):
            x = batch["x"].to(device)
            lengths = batch["length"].to(device).unsqueeze(1)
            frames = torch.arange(x.shape[1], device=device).unsqueeze(0)
            valid = (frames >= lengths // 4) & (frames < lengths)
            if combo != "all":
                combos = [TRAIN_COMBOS[combo]]
            elif args.stage == "har":
                combos = [random.choice(list(TRAIN_COMBOS.values()))]
            else:
                combos = TRAIN_COMBOS.values()
            for sensors in combos:
                masked = mask_imus(x, sensors)
                optimizer.zero_grad()
                if args.stage == "har":
                    loss = F.cross_entropy(model.logits(masked, batch["length"].to(device)), batch["activity"].to(device))
                elif args.stage == "jre":
                    logits, _ = model(masked, lengths=batch["length"].to(device))
                    labels = batch["jrmap"].to(device)
                    if config.get("jre_loss", "mse") == "kl":
                        labels = labels / labels.sum(-1, keepdim=True).clamp_min(1e-8)
                        labels = labels.unsqueeze(1).expand_as(logits)
                        loss = F.kl_div(logits[valid].log_softmax(-1), labels[valid], reduction="sum") / len(x)
                    else:
                        labels = labels.unsqueeze(1).expand_as(logits)
                        loss = F.mse_loss(logits[valid], labels[valid])
                else:
                    pred = model(masked, args.mode, batch["length"].to(device))
                    target = batch["pose"].to(device)
                    loss = F.mse_loss(pred[valid], target[valid])
                    if args.jitter_weight:
                        valid_jerk = valid[:, 3:] & valid[:, :-3]
                        if valid_jerk.any():
                            loss = loss + args.jitter_weight * F.mse_loss(third_difference(pred)[valid_jerk], third_difference(target)[valid_jerk])
                if not torch.isfinite(loss):
                    raise ValueError("Training loss is non-finite")
                loss.backward(); optimizer.step()
                total += loss.item() * len(x)
                count += len(x)
            if args.max_batches and index + 1 >= args.max_batches:
                break
        value = total / count
        history.append({"epoch": epoch, "loss": value})
        print("[{}] epoch {}/{} loss={:.8f}".format(args.stage, epoch, epochs, value), flush=True)
        metadata.update(epoch=epoch, training_loss=value, partial=bool(args.max_batches))
        if value < best:
            best = value
            save_checkpoint(run_dir / "best.pth", model, metadata)
        save_checkpoint(run_dir / "last.pth", model, metadata)
    import json
    (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return {"checkpoint": str(run_dir / "best.pth"), "selection": metadata["selection"], "partial": bool(args.max_batches)}
