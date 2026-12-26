"""Explicit, trusted checkpoint loading and portable inference-only exports."""
import inspect
from pathlib import Path

import torch


def trusted_load(path):
    # Checkpoints and legacy samples are pickle-based. Only load trusted assets.
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = False
    return torch.load(path, **options)


def save_checkpoint(path, model, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    temp = path.with_suffix(".tmp")
    torch.save({"model": state, "jrposer": metadata}, temp)
    temp.replace(path)
