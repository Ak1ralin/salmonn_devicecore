# salmonn_devicecore

Small runtime helpers for code that needs to run on CUDA, Ascend NPU, or CPU.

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
from salmonn_devicecore.runtime import get_device, synchronize
from salmonn_devicecore import autocast, GradScaler

device = get_device(local_rank=0)
synchronize()
```

`torch_npu` is detected when it is available, but it is not imported as a required package dependency because NPU environments usually need a version that matches the local CANN/PyTorch stack.
