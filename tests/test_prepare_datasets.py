import collections
import contextlib
import csv
import io
import json
import math
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from tools import prepare_datasets as prep


def raw_file(path, frames=8, dataset="IMUPoser"):
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = 5 if dataset == "IMUPoser" else 17
    acc = torch.arange(1, channels + 1).float().reshape(1, channels, 1).expand(frames, channels, 3).clone()
    ori = torch.eye(3).reshape(1, 1, 3, 3).repeat(frames, channels, 1, 1)
    pose = torch.zeros(frames, 72)
    packet = {"imu": torch.cat((acc.flatten(1), ori.flatten(1)), 1), "pose": pose}
    if dataset == "DIP_IMU":
        packet = {"imu_acc": acc.numpy(), "imu_ori": ori.numpy(), "gt": pose.numpy()}
    with path.open("wb") as stream:
        pickle.dump(packet, stream)


def row(recording="00.pkl", start=0, end=-1):
    return {"dataset": "IMUPoser", "subject": "p_06", "recording": recording,
            "activity_id": 0, "activity": "Clapping", "start": start, "end": end, "split": "train"}


class DatasetPreparationTests(unittest.TestCase):
    def test_annotation_profiles_and_classes(self):
        path = Path(prep.__file__).resolve().parents[1] / "annotations/activity_intervals.csv"
        all_rows = prep.read_annotations(path, profile="all-annotated")
        original = prep.read_annotations(path)
        self.assertEqual(len(all_rows), 510)
        self.assertEqual(len(original), 507)
        self.assertEqual(collections.Counter(r["dataset"] for r in original), {"DIP_IMU": 182, "IMUPoser": 325})
        for split, count in (("train", 21), ("test", 19)):
            self.assertEqual(len({r["activity_id"] for r in original if r["dataset"] == "DIP_IMU" and r["split"] == split}), count)

    def test_original_imuposer_wrist_first_order_and_zero_pelvis(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "0. Clapping.pkl"
            raw_file(path)
            data = prep.load_recording(path, "IMUPoser", "wrist-first")
            self.assertEqual(data["acc.pt"][0, [20, 21, 1, 2, 15], 0].tolist(), [1, 2, 3, 4, 5])
            self.assertEqual(data["acc.pt"][:, 0].abs().sum().item(), 0)
            self.assertEqual(data["ori.pt"][:, 0].abs().sum().item(), 0)
            legacy = prep.load_recording(path, "IMUPoser", "pocket-first")
            self.assertEqual(legacy["acc.pt"][0, [1, 2, 15, 20, 21], 0].tolist(), [1, 2, 3, 4, 5])

    def test_dip_mapping_and_25fps_downsampling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "01.pkl"
            raw_file(path, frames=12, dataset="DIP_IMU")
            data = prep.load_recording(path, "DIP_IMU", "wrist-first")
            self.assertEqual(len(data["pose.pt"]), 5)
            self.assertEqual(data["acc.pt"][0, prep.DIP_JOINTS, 0].tolist(), [c + 1 for c in prep.DIP_CHANNELS])

    def test_global_rotations_identity_and_root_propagation(self):
        pose = torch.zeros(2, 72)
        pose[1, 2] = math.pi / 2
        rot = prep.global_rotations(pose)
        self.assertTrue(torch.allclose(rot[0], torch.eye(3).expand(24, 3, 3), atol=1e-6))
        expected = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        self.assertTrue(torch.allclose(rot[1], expected.expand(24, 3, 3), atol=1e-6))

    def test_final_frame_clipping_and_recording_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_file(root / "P6/0. Clapping.pkl", frames=590)
            raw_file(root / "P6/12. Clapping.pkl", frames=204)
            plan = prep.make_plan([row(start=112), row("12.pkl")], {"IMUPoser": root}, "wrist-first", "error")
            self.assertEqual([r["frames"] for r in plan], [478, 204])
            self.assertEqual(len({r["segment"] for r in plan}), 2)
            with self.assertRaises(ValueError):
                prep.make_plan([row(start=500, end=700)], {"IMUPoser": root}, "wrist-first", "error")
            clipped = prep.make_plan([row(start=500, end=700)], {"IMUPoser": root}, "wrist-first", "clip")[0]
            self.assertEqual((clipped["frames"], clipped["end"], clipped["requested_end"]), (90, 590, 700))

    def test_missing_and_ambiguous_recordings_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                prep.find_recording(root, row())
            raw_file(root / "P6/0. First.pkl")
            raw_file(root / "P6/0. Second.pkl")
            with self.assertRaises(ValueError):
                prep.find_recording(root, row())

    def test_nonfinite_selected_poses_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "P6/0. Clapping.pkl"
            raw_file(path)
            with path.open("rb") as stream:
                packet = pickle.load(stream)
            packet["pose"][1, 0] = float("nan")
            with path.open("wb") as stream:
                pickle.dump(packet, stream)
            with self.assertRaises(ValueError):
                prep.make_plan([row()], {"IMUPoser": root}, "wrist-first", "error")

    def test_preparation_preserves_sources_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw/P6/0. Clapping.pkl"
            raw_file(raw)
            annotations = root / "annotations.csv"
            annotations.write_text("test reference")
            before = prep.sha256(raw), prep.sha256(annotations)
            plan = prep.make_plan([row(start=2)], {"IMUPoser": root / "raw"}, "wrist-first", "error")
            output = root / "prepared"
            with contextlib.redirect_stdout(io.StringIO()):
                prep.prepare(plan, output, annotations, "wrist-first", "experiment")
            self.assertEqual(before, (prep.sha256(raw), prep.sha256(annotations)))
            sample = output / plan[0]["segment"]
            for name in prep.NAMES:
                tensor = torch.load(sample / name)
                self.assertEqual(len(tensor), 6)
                self.assertTrue(torch.isfinite(tensor).all())
            self.assertEqual(json.loads((sample / "segment_meta.json").read_text())["target_fps"], 25)
            self.assertEqual(json.loads((output / "manifest.json").read_text())["status"], "complete")
            with self.assertRaises(FileExistsError):
                prep.prepare(plan, output, annotations, "wrist-first", "experiment")
            with self.assertRaises(ValueError):
                prep.prepare(plan, root / "raw/new_output", annotations, "wrist-first", "experiment")

    def test_check_only_creates_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "not_created"
            argv = ["prepare", "--check-only", "--output", str(output)]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(prep, "read_annotations", return_value=[row()]), mock.patch.object(prep, "make_plan", return_value=[dict(row(), clipped=False)]), contextlib.redirect_stdout(io.StringIO()):
                prep.main()
            self.assertFalse(output.exists())

    def test_default_output_is_generic(self):
        with mock.patch.object(sys, "argv", ["prepare"]), mock.patch.object(prep, "read_annotations", return_value=[row()]), mock.patch.object(prep, "make_plan", return_value=[dict(row(), clipped=False)]), mock.patch.object(prep, "prepare") as prepare, contextlib.redirect_stdout(io.StringIO()):
            prep.main()
        self.assertEqual(prepare.call_args[0][1], Path("data/dataset_work"))


if __name__ == "__main__":
    unittest.main()
