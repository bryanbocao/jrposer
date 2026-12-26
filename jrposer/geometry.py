"""Rotation conversions and zero-shape SMPL kinematics for evaluation."""
import math
import pickle

import numpy as np
import torch
import torch.nn.functional as F


def matrix_to_r6d(matrix):
    return matrix.reshape(-1, 3, 3)[:, :, :2].transpose(1, 2).reshape(*matrix.shape[:-2], 6)


def r6d_to_matrix(values):
    first, second = values[..., :3], values[..., 3:]
    first = F.normalize(first, dim=-1)
    second = F.normalize(second - (first * second).sum(-1, keepdim=True) * first, dim=-1)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-1)


def axis_angle_to_matrix(values):
    theta = values.norm(dim=-1, keepdim=True)
    axis = values / theta.clamp_min(1e-12)
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*values.shape[:-1], 3, 3)
    identity = torch.eye(3, device=values.device, dtype=values.dtype)
    outer = axis.unsqueeze(-1) * axis.unsqueeze(-2)
    return theta.cos().unsqueeze(-1) * identity + (1 - theta.cos()).unsqueeze(-1) * outer + theta.sin().unsqueeze(-1) * skew


def angle_deg(first, second):
    relative = first.transpose(-1, -2) @ second
    cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return cosine.clamp(-1, 1).acos() * (180 / math.pi)


class BodyModel:
    """Licensed SMPL asset is external. Mean shape, no pose blendshapes."""
    def __init__(self, path, device="cpu"):
        with open(path, "rb") as stream:
            data = pickle.load(stream, encoding="latin1")
        joints = np.array(data["J"])
        self.joints = torch.as_tensor(joints - joints[:1], dtype=torch.float32, device=device)
        self.vertices = torch.as_tensor(np.array(data["v_template"]) - joints[:1], dtype=torch.float32, device=device)
        self.weights = torch.as_tensor(np.array(data["weights"]), dtype=torch.float32, device=device)
        self.parents = [int(p) for p in data["kintree_table"][0]]
        self.parents[0] = -1

    def forward(self, rotations, mesh=False):
        rotations = rotations.reshape(-1, 24, 3, 3)
        global_r, positions = [], []
        for index, parent in enumerate(self.parents):
            if parent < 0:
                global_r.append(rotations[:, index])
                positions.append(self.joints[index].expand(len(rotations), -1))
            else:
                global_r.append(global_r[parent] @ rotations[:, index])
                bone = self.joints[index] - self.joints[parent]
                positions.append(positions[parent] + (global_r[parent] @ bone[:, None]).squeeze(-1))
        global_r, positions = torch.stack(global_r, 1), torch.stack(positions, 1)
        if not mesh:
            return global_r, positions
        offsets = positions - (global_r @ self.joints[None, :, :, None]).squeeze(-1)
        blended_r = torch.einsum("vj,bjkl->bvkl", self.weights, global_r)
        blended_t = torch.einsum("vj,bjk->bvk", self.weights, offsets)
        vertices = (blended_r @ self.vertices[None, :, :, None]).squeeze(-1) + blended_t
        return global_r, positions, vertices
