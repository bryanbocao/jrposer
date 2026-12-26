import contextlib
import csv
import io
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from jrposer import cli
from jrposer.configuration import load_config
from jrposer.geometry import BodyModel, matrix_to_r6d
from jrposer.metrics import frame_metrics, window_jitter
from jrposer.models import HAR, JRPoser


torch.set_num_threads(1)


def toy_body(path):
    points = np.zeros((24, 3), dtype=np.float32)
    points[:, 1] = np.arange(24) * 0.02
    payload = {"J": points, "v_template": points.copy(),
               "weights": np.eye(24, dtype=np.float32),
               "kintree_table": np.array([[0] + list(range(23)), list(range(24))])}
    with path.open("wb") as stream:
        pickle.dump(payload, stream)


def sample(path, length):
    path.mkdir(parents=True)
    torch.save(torch.randn(length, 24, 3) * 0.1, path / "acc.pt")
    torch.save(torch.eye(3).repeat(length, 24, 1, 1), path / "ori.pt")
    torch.save(torch.zeros(length, 72), path / "pose.pt")
    (path / "segment_meta.json").write_text(json.dumps({"target_fps": 25}))


class TrainingEvaluationTests(unittest.TestCase):
    def test_shared_paths_before_or_after_command(self):
        command = ["evaluate", "--dataset", "IMUPoser", "--model", "local.pth", "--run", "test"]
        paths = ["--data-root", "custom/data", "--smpl-file", "custom/body.pkl", "--config", "custom.json"]
        before = cli.parser().parse_args(paths + command)
        after = cli.parser().parse_args(command + paths)
        self.assertEqual(vars(before), vars(after))
        self.assertEqual(after.data_root, "custom/data")

    def test_three_stage_cli_and_all_metric_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data/dataset_work"
            sample(data / "processed_IMUPoser/train/p_01/A00/F0_F126", 126)
            sample(data / "processed_IMUPoser/train/p_01/A00/F127_F133", 6)
            sample(data / "processed_IMUPoser/test/p_09/A00/F0_Fend", 8)
            hsic = root / "jrmaps/processed_IMUPoser/train/corr/inter_joint/A00"
            hsic.mkdir(parents=True)
            torch.save(torch.eye(6) * 0.02, hsic / "jrmap.pt")
            body = root / "body.pkl"
            toy_body(body)
            config = load_config()
            config.update(hidden=8, layers=1, batch_size=2)
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            common = ["--config", str(config_path), "--data-root", str(data)]
            limits = ["--device", "cpu", "--epochs", "1", "--batch-size", "2", "--max-batches", "1", "--combo", "lw_rw_h", "--pad-short"]
            with mock.patch("jrposer.cli.ROOT", root), mock.patch("jrposer.configuration.ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(common + ["train", "har", "--dataset", "IMUPoser", "--run", "har"] + limits), 0)
                har = root / "runs/har/best.pth"
                self.assertEqual(cli.main(common + ["train", "jre", "--dataset", "IMUPoser", "--run", "jre", "--har-model", str(har), "--jrmap-root", str(root / "jrmaps")] + limits), 0)
                jre = root / "runs/jre/best.pth"
                self.assertEqual(cli.main(common + ["train", "pe", "--dataset", "IMUPoser", "--run", "pe", "--har-model", str(har), "--jre-model", str(jre)] + limits), 0)
                pe = root / "runs/pe/best.pth"
                self.assertEqual(cli.main(common + ["--smpl-file", str(body), "evaluate", "--dataset", "IMUPoser", "--model", str(pe), "--run", "eval", "--device", "cpu", "--combo", "lw_rw_h", "--max-segments", "1"]), 0)
            report = json.loads((root / "runs/eval/metrics.json").read_text())
            self.assertEqual(report["segments"], 1)
            self.assertTrue(report["partial"])
            self.assertEqual(report["jitter"], "window_valid_frames_only")
            self.assertIn("MPJVE_root_aligned_mean", report["rows"][0])
            with (root / "runs/eval/metrics.tsv").open() as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertTrue(rows)
            for row in rows:
                for key, value in row.items():
                    if key.endswith(("_mean", "_std")):
                        self.assertTrue(np.isfinite(float(value)), key)

    def test_har_selects_last_real_frame(self):
        model = HAR(hidden=8).eval()
        x = torch.randn(2, 7, 54)
        lengths = torch.tensor([3, 7])
        expected = model.classifier(model.net_s1(x)[torch.arange(2), lengths - 1])
        self.assertTrue(torch.allclose(model.logits(x, lengths), expected))

    def test_frozen_modules_and_model_shapes(self):
        model = JRPoser(hidden=8, layers=1)
        model.train()
        self.assertFalse(model.act_classifier.training)
        self.assertFalse(model.jrmap_estimator.training)
        self.assertTrue(model.net_s1.training)
        x = torch.zeros(1, 8, 54)
        self.assertEqual(model(x, lengths=torch.tensor([6])).shape, (1, 8, 144))

    def test_metrics_zero_on_identical_rest_pose_and_padding_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            body_path = Path(directory) / "body.pkl"
            toy_body(body_path)
            body = BodyModel(body_path)
            pose = matrix_to_r6d(torch.eye(3).expand(1, 24, 3, 3)).reshape(1, 144)
            values = frame_metrics(body, pose, pose)
            self.assertTrue(all(torch.allclose(v, torch.zeros_like(v), atol=1e-5) for v in values.values()))
            padded = torch.zeros(1, 125, 144)
            padded[:, :6] = pose
            self.assertLess(window_jitter(body, padded, lengths=torch.tensor([6])).item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
