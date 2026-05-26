from contextlib import nullcontext

import torch

try:
    import torch_npu  # noqa: F401
except Exception:
    pass


def is_npu():
    return hasattr(torch, "npu") and torch.npu.is_available()


def is_cuda():
    return torch.cuda.is_available()


def is_accelerator_available():
    return is_npu() or is_cuda()


def get_device_type():
    if is_npu():
        return "npu"
    if is_cuda():
        return "cuda"
    return "cpu"


def get_backend():
    return "hccl" if is_npu() else "nccl"


def get_device(local_rank=0):
    if is_npu():
        torch.npu.set_device(local_rank)
        return torch.device(f"npu:{local_rank}")

    if is_cuda():
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")

    return torch.device("cpu")


def empty_cache():
    if is_npu():
        torch.npu.empty_cache()
    elif is_cuda():
        torch.cuda.empty_cache()


def get_current_device():
    if is_npu():
        index = torch.npu.current_device() if hasattr(torch.npu, "current_device") else 0
        return torch.device(f"npu:{index}")
    if is_cuda():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


def max_memory_allocated():
    if is_npu() and hasattr(torch.npu, "max_memory_allocated"):
        return torch.npu.max_memory_allocated()
    if is_cuda():
        return torch.cuda.max_memory_allocated()
    return 0


def get_onnx_provider():
    return "CUDAExecutionProvider" if is_cuda() else "CPUExecutionProvider"


def supports_fp16():
    return is_accelerator_available()


def has_tensorrt_support():
    return is_cuda()


def get_device_count():
    if is_npu() and hasattr(torch.npu, "device_count"):
        return torch.npu.device_count()
    if is_cuda():
        return torch.cuda.device_count()
    return 0


def get_stream_context(device):
    if is_cuda():
        return torch.cuda.stream(torch.cuda.Stream(device))
    if is_npu() and hasattr(torch.npu, "Stream") and hasattr(torch.npu, "stream"):
        return torch.npu.stream(torch.npu.Stream(device))
    return nullcontext()


def synchronize():
    if is_npu() and hasattr(torch.npu, "synchronize"):
        torch.npu.synchronize()
    elif is_cuda():
        torch.cuda.synchronize()


def manual_seed_all(seed):
    if is_npu() and hasattr(torch.npu, "manual_seed_all"):
        torch.npu.manual_seed_all(seed)
    elif is_cuda():
        torch.cuda.manual_seed_all(seed)


def get_rng_state_key():
    if is_npu():
        return "npu"
    if is_cuda():
        return "cuda"
    return None


def get_rng_state(distributed=False):
    if is_npu():
        if distributed:
            return torch.npu.random.get_rng_state_all()
        return torch.npu.random.get_rng_state()
    if is_cuda():
        if distributed:
            return torch.cuda.random.get_rng_state_all()
        return torch.cuda.random.get_rng_state()
    return None


def set_rng_state(state, distributed=False):
    if state is None:
        return
    if is_npu():
        if distributed:
            torch.npu.random.set_rng_state_all(state)
        else:
            torch.npu.random.set_rng_state(state)
        return
    if is_cuda():
        if distributed:
            torch.cuda.random.set_rng_state_all(state)
        else:
            torch.cuda.random.set_rng_state(state)
