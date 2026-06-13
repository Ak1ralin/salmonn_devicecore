# salmonn_devicecore

Small runtime helpers for code that needs to run on CUDA, Ascend NPU, or CPU.

The package prefers Ascend NPU when `torch_npu` is available, then CUDA, then CPU.

## Install from GitHub

```bash
pip install git+https://github.com/Ak1ralin/salmonn_devicecore.git
```

This package pins `torch==2.7.1` and `torch-npu==2.7.1`, which matches CANN 8.3.RC1.
The pinned Ascend NPU stack requires Linux on Python 3.9-3.11, matching the published `torch-npu==2.7.1` wheels.

If your CANN stack needs a different PyTorch/torch-npu pair, change the dependency pins in `pyproject.toml`, or install your matched stack and then install this package without dependency resolution:

```bash
pip install torch==<pytorch-version>
pip install torch-npu==<torch-npu-version>
pip install --no-deps git+https://github.com/Ak1ralin/salmonn_devicecore.git
```

## Usage

```python
from salmonn_devicecore import GradScaler, autocast, get_backend, setup_device, synchronize

device = setup_device(device=0)
backend = get_backend()

with autocast():
    ...

synchronize()
```

Use `get_device(device)` when you only need a `torch.device` object for the selected backend. 

Use `set_device(device)` when you want to mirror the backend's native `set_device` call, 

or `setup_device(device)` when the current process should bind to a specific accelerator device.

`torch_npu` is imported during backend detection. If it is installed but fails to import, `get_torch_npu_import_error()` returns the captured exception for debugging.

`get_onnx_provider()` falls back to `CPUExecutionProvider` when the preferred accelerator provider is unavailable, and raises when ONNX Runtime is missing or no compatible execution provider is available.

Backend defaults:
- NPU: `hccl`
- CUDA: `nccl`
- CPU: `gloo`

ONNX Runtime provider preference:
- NPU: `CANNExecutionProvider`
- CUDA: `TensorrtExecutionProvider`, then `CUDAExecutionProvider`
- CPU: `CPUExecutionProvider`
- Fallback: `CPUExecutionProvider`
