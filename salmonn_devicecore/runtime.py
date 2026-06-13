from contextlib import nullcontext
from importlib import util as importlib_util

import torch


# Optional backend registration

_TORCH_NPU_IMPORT_ERROR = None

if importlib_util.find_spec("torch_npu") is not None:
    try:
        import torch_npu  # noqa: F401
    except Exception as exc:
        _TORCH_NPU_IMPORT_ERROR = exc


# Internal helpers

def _backend_is_available(backend):
    if backend is None:
        return False
    return bool(_require_backend_attr(backend, "is_available")())


def _get_backend_module(device_type):
    return getattr(torch, device_type, None)


def _require_backend_attr(backend, attr_name):
    attr = getattr(backend, attr_name, None)
    if attr is None:
        api_path = getattr(backend, "__name__", type(backend).__name__)
        raise RuntimeError(f"{api_path}.{attr_name} is not available.")
    return attr


def _raise_torch_npu_import_error():
    if _TORCH_NPU_IMPORT_ERROR is not None:
        raise RuntimeError("torch_npu is installed but failed to import.") from (
            _TORCH_NPU_IMPORT_ERROR
        )


def _device_type_from(device):
    if device is None or isinstance(device, int):
        return get_device_type()
    if isinstance(device, torch.device):
        return device.type
    if isinstance(device, str):
        return device.split(":", 1)[0]
    try:
        return torch.device(device).type
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Cannot infer device type from {device!r}.") from exc


def _require_device_type_available(device_type):
    if device_type == "cpu":
        return
    if device_type == "cuda":
        if not is_cuda():
            raise RuntimeError("CUDA was requested, but torch.cuda is not available.")
        return
    if device_type == "npu":
        if not is_npu():
            raise RuntimeError("NPU was requested, but torch.npu is not available.")
        return
    raise RuntimeError(f"Unsupported device type: {device_type}.")


def _normalize_device_arg(device):
    if device is None or isinstance(device, int):
        return device
    try:
        return torch.device(device)
    except (TypeError, ValueError, RuntimeError):
        return device


def _device_index_from(device):
    if device is None or isinstance(device, int):
        return device
    try:
        return torch.device(device).index
    except (TypeError, ValueError, RuntimeError):
        return device


def _make_device(device_type, device_index):
    if device_index is None:
        return torch.device(device_type)
    return torch.device(f"{device_type}:{device_index}")


def _new_stream(backend, device):
    device = _normalize_device_arg(device)
    stream_cls = _require_backend_attr(backend, "Stream")
    if device is None:
        return stream_cls()
    return stream_cls(device)


def _available_onnx_providers():
    if importlib_util.find_spec("onnxruntime") is None:
        return set()

    import onnxruntime as ort

    return set(ort.get_available_providers())


# Public API

def is_npu():
    _raise_torch_npu_import_error()
    return _backend_is_available(_get_backend_module("npu"))


def get_torch_npu_import_error():
    return _TORCH_NPU_IMPORT_ERROR


def is_cuda():
    return _backend_is_available(_get_backend_module("cuda"))


def is_accelerator_available():
    return is_npu() or is_cuda()


def get_device_type():
    if is_npu():
        return "npu"
    if is_cuda():
        return "cuda"
    return "cpu"


def get_backend():
    if is_npu():
        return "hccl"
    if is_cuda():
        return "nccl"
    return "gloo"


def set_device(device=0):
    if is_npu():
        return _require_backend_attr(torch.npu, "set_device")(device)

    if is_cuda():
        return _require_backend_attr(torch.cuda, "set_device")(device)


def get_device(device=0):
    device_index = _device_index_from(device)

    if is_npu():
        return _make_device("npu", device_index)

    if is_cuda():
        return _make_device("cuda", device_index)

    return torch.device("cpu")


def setup_device(device=0):
    set_device(device)
    return get_device(device)


def empty_cache():
    if is_npu():
        return _require_backend_attr(torch.npu, "empty_cache")()
    elif is_cuda():
        return _require_backend_attr(torch.cuda, "empty_cache")()


def get_current_device():
    if is_npu():
        current_device_fn = _require_backend_attr(torch.npu, "current_device")
        return torch.device(f"npu:{current_device_fn()}")
    if is_cuda():
        current_device_fn = _require_backend_attr(torch.cuda, "current_device")
        return torch.device(f"cuda:{current_device_fn()}")
    return torch.device("cpu")


def max_memory_allocated(*args, **kwargs):
    if is_npu():
        return _require_backend_attr(torch.npu, "max_memory_allocated")(
            *args, **kwargs
        )
    if is_cuda():
        return _require_backend_attr(torch.cuda, "max_memory_allocated")(
            *args, **kwargs
        )
    return 0


def get_onnx_provider():
    available_providers = _available_onnx_providers()
    preferred_providers = {
        "npu": ("CANNExecutionProvider",),
        "cuda": ("TensorrtExecutionProvider", "CUDAExecutionProvider"),
        "cpu": ("CPUExecutionProvider",),
    }[get_device_type()]

    for provider in preferred_providers:
        if provider in available_providers:
            return provider

    if "CPUExecutionProvider" in available_providers:
        return "CPUExecutionProvider"

    expected = ", ".join(preferred_providers)
    available = ", ".join(sorted(available_providers)) if available_providers else "none"
    raise RuntimeError(
        f"No preferred onnxruntime provider is available. "
        f"Expected one of: {expected}. Available providers: {available}."
    )


def supports_fp16():
    device_type = get_device_type()

    if device_type == "npu":
        return True

    if device_type == "cuda":
        get_device_capability_fn = _require_backend_attr(
            torch.cuda, "get_device_capability"
        )
        device_capability = get_device_capability_fn()
        return tuple(device_capability) >= (5, 3)

    return False


def has_tensorrt_support():
    if not is_cuda():
        return False
    if importlib_util.find_spec("tensorrt") is not None:
        return True

    available_providers = _available_onnx_providers()
    return "TensorrtExecutionProvider" in available_providers


def get_device_count():
    if is_npu():
        return _require_backend_attr(torch.npu, "device_count")()
    if is_cuda():
        return _require_backend_attr(torch.cuda, "device_count")()
    return 0


def get_stream_context(device=None):
    device_type = _device_type_from(device)
    _require_device_type_available(device_type)
    if device_type == "cuda":
        stream_context_fn = _require_backend_attr(torch.cuda, "stream")
        return stream_context_fn(_new_stream(torch.cuda, device))
    if device_type == "npu":
        stream_context_fn = _require_backend_attr(torch.npu, "stream")
        return stream_context_fn(_new_stream(torch.npu, device))
    return nullcontext()


def synchronize(*args, **kwargs):
    if is_npu():
        return _require_backend_attr(torch.npu, "synchronize")(*args, **kwargs)
    elif is_cuda():
        return _require_backend_attr(torch.cuda, "synchronize")(*args, **kwargs)


def manual_seed_all(seed):
    if is_npu():
        return _require_backend_attr(torch.npu, "manual_seed_all")(seed)
    elif is_cuda():
        return _require_backend_attr(torch.cuda, "manual_seed_all")(seed)
    else:
        return _require_backend_attr(torch, "manual_seed")(seed)


def get_rng_state(device=None):
    device_type = _device_type_from(device)
    _require_device_type_available(device_type)

    if device_type == "npu":
        if device is None:
            return torch.npu.random.get_rng_state()
        return torch.npu.random.get_rng_state(device)

    if device_type == "cuda":
        if device is None:
            return torch.cuda.random.get_rng_state()
        return torch.cuda.random.get_rng_state(device)

    return _require_backend_attr(torch, "get_rng_state")()


def get_rng_state_all():
    if is_npu():
        return torch.npu.random.get_rng_state_all()
    if is_cuda():
        return torch.cuda.random.get_rng_state_all()
    return [_require_backend_attr(torch, "get_rng_state")()]


def set_rng_state(state, device=None):
    if state is None:
        raise ValueError("state must not be None.")

    device_type = _device_type_from(device)
    _require_device_type_available(device_type)

    if device_type == "npu":
        if device is None:
            return torch.npu.random.set_rng_state(state)
        return torch.npu.random.set_rng_state(state, device)

    if device_type == "cuda":
        if device is None:
            return torch.cuda.random.set_rng_state(state)
        return torch.cuda.random.set_rng_state(state, device)

    return _require_backend_attr(torch, "set_rng_state")(state)


def set_rng_state_all(states):
    if states is None:
        raise ValueError("states must not be None.")

    if is_npu():
        return torch.npu.random.set_rng_state_all(states)
    if is_cuda():
        return torch.cuda.random.set_rng_state_all(states)
    try:
        cpu_state = states[0]
    except (TypeError, IndexError) as exc:
        raise ValueError("states must contain at least one RNG state.")
    return _require_backend_attr(torch, "set_rng_state")(cpu_state)
