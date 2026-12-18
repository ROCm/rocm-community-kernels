# scale-hip

> [!IMPORTANT]
> Test kernel for the pull request CI, not a real kernel: it exercises the compiled
> (HIP / C++) path on the MI350, the build of the cached ROCm 7.1 variant,
> `kernel-builder check-abi` and the GPU test. It is never merged or published. Like
> every community kernel, it is not supported by AMD.

It implements the `add-community-kernel` skill's `scale(x, factor)` example as a HIP
kernel with a Torch op..

- **Source:** written for this repository (the skill's HIP template).
- **Licence:** MIT, with its text in `LICENSE`.
- **Tested on:** MI350 (gfx950).
- **Maintainers:** @RichardChamberlain1

## Usage

```python
import torch
from kernels import get_kernel

scale_hip = get_kernel("rocm-community/scale-hip", version=1)
y = scale_hip.scale(torch.randn(1024, device="cuda"), 2.0)
```
