"""Source-compatible error definitions, with population standard deviations."""
import math

import torch

from .geometry import angle_deg, r6d_to_matrix

METRICS = ("MPJPE", "MPJPE_root_orient_aligned", "MPJRE", "RootRot",
           "MPJRE_root_aligned", "MPJVE", "MPJVE_root_aligned", "GAE", "Jitter")
UNITS = {"MPJPE": "cm", "MPJPE_root_orient_aligned": "cm", "MPJVE": "cm",
         "MPJVE_root_aligned": "cm", "MPJRE": "deg", "RootRot": "deg",
         "MPJRE_root_aligned": "deg", "GAE": "deg", "Jitter": "10^2 m/s^3"}


class Moments:
    def __init__(self):
        self.count, self.total, self.squared = 0, 0.0, 0.0

    def update(self, values):
        values = values.detach().cpu().double().reshape(-1)
        if not torch.isfinite(values).all():
            raise ValueError("Metric contains non-finite values")
        self.count += values.numel()
        self.total += values.sum().item()
        self.squared += values.square().sum().item()

    def summary(self):
        if not self.count:
            return {"mean": None, "std": None, "count": 0}
        mean = self.total / self.count
        return {"mean": mean, "std": math.sqrt(max(0, self.squared / self.count - mean ** 2)), "count": self.count}


def frame_metrics(body, pred, target):
    pred = r6d_to_matrix(pred.reshape(-1, 24, 6))
    target = r6d_to_matrix(target.reshape(-1, 24, 6))
    aligned = pred.clone()
    aligned[:, 0] = target[:, 0]
    gp, jp, vp = body.forward(pred, mesh=True)
    gt, jt, vt = body.forward(target, mesh=True)
    ga, ja, va = body.forward(aligned, mesh=True)
    root_p, root_t = gp[:, :1].transpose(-1, -2), gt[:, :1].transpose(-1, -2)
    return {
        "MPJPE": ((jp - jp[:, :1]) - (jt - jt[:, :1])).norm(dim=-1).mean(-1) * 100,
        "MPJPE_root_orient_aligned": ((ja - ja[:, :1]) - (jt - jt[:, :1])).norm(dim=-1).mean(-1) * 100,
        "MPJRE": angle_deg(pred[:, 1:], target[:, 1:]).mean(-1),
        "RootRot": angle_deg(pred[:, 0], target[:, 0]),
        "MPJRE_root_aligned": angle_deg((root_p @ gp)[:, 1:], (root_t @ gt)[:, 1:]).mean(-1),
        "MPJVE": ((vp - jp[:, :1]) - (vt - jt[:, :1])).norm(dim=-1).mean(-1) * 100,
        "MPJVE_root_aligned": ((va - ja[:, :1]) - (vt - jt[:, :1])).norm(dim=-1).mean(-1) * 100,
        "GAE": angle_deg(gp, gt).mean(-1),
    }


def window_jitter(body, pred, fps=25, lengths=None):
    batch, length, _ = pred.shape
    _, joints = body.forward(r6d_to_matrix(pred.reshape(-1, 24, 6)))
    joints = joints.reshape(batch, length, 24, 3)
    jerk = joints[:, 3:] - 3 * joints[:, 2:-1] + 3 * joints[:, 1:-2] - joints[:, :-3]
    magnitude = jerk.norm(dim=-1)
    if lengths is None:
        average = magnitude.mean(dim=(1, 2))
    else:
        valid = torch.arange(length - 3, device=pred.device)[None] < (lengths[:, None] - 3).clamp_min(0)
        denominator = (valid.sum(1) * 24).clamp_min(1)
        average = (magnitude * valid[:, :, None]).sum((1, 2)) / denominator
    return average * (fps ** 3) / 100
