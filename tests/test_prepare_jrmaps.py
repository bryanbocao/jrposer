import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
from tools import prepare_jrmaps as maps


def rotations(frames):
    angle = torch.linspace(-0.7, 0.7, frames)
    result = torch.eye(3).repeat(frames, 24, 1, 1)
    for joint in (0, 1):
        result[:, joint, 0, 0] = angle.cos()
        result[:, joint, 1, 1] = angle.cos()
        result[:, joint, 0, 1] = -angle.sin()
        result[:, joint, 1, 0] = angle.sin()
    return result


class HSICPreparationTests(unittest.TestCase):
    def test_scores_symmetric_and_duplicate_signals_dependent(self):
        value = rotations(40)[:, maps.JOINTS]
        target, raw = maps.hsic_map(value, return_raw=True)
        self.assertEqual(target.shape, (6, 6))
        self.assertTrue(torch.isfinite(raw).all())
        self.assertTrue(torch.allclose(raw, raw.T, atol=1e-7))
        self.assertTrue((target >= 0).all())
        self.assertGreater(target[0, 1].item(), 0)
        self.assertAlmostEqual(target[0, 1].item(), target[0, 0].item(), places=6)

    def test_constant_motion_is_zero_and_short_invalid_inputs_fail(self):
        constant = torch.eye(3).repeat(24, 6, 1, 1)
        self.assertTrue(torch.allclose(maps.hsic_map(constant), torch.zeros(6, 6), atol=1e-6))
        with self.assertRaises(ValueError):
            maps.hsic_map(constant[:3])
        with self.assertRaises(ValueError):
            maps.hsic_map(torch.zeros(8, 24, 3, 3))

    def test_only_train_is_read_and_outputs_are_new(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "dataset_work"
            train = data / "processed_IMUPoser/train/p_01/A00/F0_Fend"
            test = data / "processed_IMUPoser/test/p_09/A00/F0_Fend"
            train.mkdir(parents=True)
            test.mkdir(parents=True)
            torch.save(rotations(40), train / "vrot.pt")
            (train / "segment_meta.json").write_text(json.dumps({"target_fps": 25}))
            (test / "vrot.pt").write_bytes(b"must never be read")
            before = maps.file_hash(train / "vrot.pt")
            output = root / "jrmaps"
            with contextlib.redirect_stdout(io.StringIO()):
                result = maps.prepare(data, "IMUPoser", output, max_frames=16)
            self.assertEqual(len(result), 1)
            folder = output / "processed_IMUPoser/train/corr/inter_joint/A00"
            self.assertTrue((folder / "jrmap.pt").is_file())
            self.assertTrue((folder / "jrmap_unclipped.pt").is_file())
            meta = json.loads((folder / "jrmap.json").read_text())
            self.assertEqual(meta["used_frames"], 16)
            self.assertEqual(meta["source_frames"], 40)
            self.assertTrue(all('/train/' in '/' + s["path"] for s in meta["sources"]))
            self.assertEqual(before, maps.file_hash(train / "vrot.pt"))
            with self.assertRaises(FileExistsError):
                maps.prepare(data, "IMUPoser", output, 16)
            with self.assertRaises(ValueError):
                maps.prepare(data, "IMUPoser", data / "nested", 16)

    def test_sampling_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i, n in enumerate((11, 13)):
                path = Path(directory) / (str(i) + ".pt")
                torch.save(rotations(n), path)
                paths.append((path, n))
            first, n, _ = maps.sample_rotations(paths, 12)
            second, _, _ = maps.sample_rotations(paths, 12)
            self.assertEqual(n, 24)
            self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
