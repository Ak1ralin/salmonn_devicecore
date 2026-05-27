# salmonn_devicecore

Small runtime helpers for code that needs to run on CUDA, Ascend NPU, or CPU.

The package prefers Ascend NPU when `torch_npu` is available, then CUDA, then CPU.

## Install from GitHub

```bash
pip install git+https://github.com/YOUR_USERNAME/salmonn_devicecore.git
```

For a private repository with SSH access:

```bash
pip install git+ssh://git@github.com/YOUR_USERNAME/salmonn_devicecore.git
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

Use `get_device(device)` when you only need a `torch.device` object for the selected backend. Use `set_device(device)` when you want to mirror the backend's native `set_device` call, or `setup_device(device)` when the current process should bind to a specific accelerator device.

`torch_npu` is detected when it is available, but it is not imported as a required package dependency because NPU environments usually need a version that matches the local CANN/PyTorch stack.
If `torch_npu` is installed but fails to import, `get_torch_npu_import_error()` returns the captured exception for debugging.
`get_onnx_provider()` raises when ONNX Runtime is missing or no compatible execution provider is available.

Backend defaults:

- NPU: `hccl`
- CUDA: `nccl`
- CPU: `gloo`

ONNX Runtime provider preference:

- NPU: `CANNExecutionProvider`
- CUDA: `TensorrtExecutionProvider`, then `CUDAExecutionProvider`
- CPU: `CPUExecutionProvider`
