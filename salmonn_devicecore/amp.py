from contextlib import nullcontext
import torch
from .runtime import get_device_type


def _amp_device_type():
    device_type = get_device_type()
    if device_type in {"npu", "cuda"}:
        return device_type
    return None


def autocast(*args, **kwargs):
    device_type = _amp_device_type()
    if device_type is None: # for cpu
        return nullcontext()
    return torch.amp.autocast(device_type, *args, **kwargs)


def GradScaler(*args, **kwargs):
    device_type = _amp_device_type()
    if device_type is None: # for cpu
        kwargs.setdefault("enabled", False)
        device_type = "cuda"
    return torch.amp.GradScaler(device_type, *args, **kwargs)
