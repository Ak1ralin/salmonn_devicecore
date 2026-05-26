from contextlib import nullcontext

import torch

from .runtime import is_npu


def autocast(*args, **kwargs):
    if is_npu():
        return torch.amp.autocast("npu", *args, **kwargs)
    if torch.cuda.is_available():
        return torch.amp.autocast("cuda", *args, **kwargs)
    return nullcontext()


def GradScaler(*args, **kwargs):
    if is_npu():
        return torch.amp.GradScaler("npu", *args, **kwargs)
    if torch.cuda.is_available():
        return torch.amp.GradScaler("cuda", *args, **kwargs)
    kwargs.setdefault("enabled", False)
    return torch.amp.GradScaler("cuda", *args, **kwargs)
