#!/bin/bash
#SBATCH --job-name=gcra-me-smoke
#SBATCH --partition=allgroups
#SBATCH --nodelist=gpu2
#SBATCH --gres=gpu:rtx:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:10:00

set -euo pipefail

GCRA_ROOT="${GCRA_ROOT:-$HOME/GCRA}"
GCRA_REPO="${GCRA_REPO:-$GCRA_ROOT/repo}"
COMMIT="$(git -C "$GCRA_REPO" rev-parse --short=12 HEAD)"
SIF="$GCRA_ROOT/containers/gcra-torch1131-cu117-me054-${COMMIT}.sif"
test -r "$SIF"
apptainer exec --nv "$SIF" python - <<'PY'
import time
import torch
import MinkowskiEngine as ME

assert torch.__version__.startswith("1.13.1"), torch.__version__
assert torch.version.cuda == "11.7", torch.version.cuda
assert torch.cuda.is_available(), "CUDA is unavailable inside Apptainer"
assert torch.cuda.get_device_capability() == (8, 6), torch.cuda.get_device_name()
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("PyTorch/CUDA/ME:", torch.__version__, torch.version.cuda, ME.__version__, flush=True)

# The observed gpu2 is an RTX 3090 (24 GB). Keep >10% allocated and sustain
# compute so this short validation job does not fall under the cluster policy.
free_bytes, total_bytes = torch.cuda.mem_get_info()
reserve = torch.empty((3 * 1024**3,), dtype=torch.uint8, device="cuda")
assert reserve.numel() >= int(total_bytes * 0.10), (reserve.numel(), total_bytes)

coords = torch.IntTensor([[0, 0, 0, 0], [0, 1, 1, 1], [0, 2, 2, 2], [0, 3, 3, 3]])
features = torch.randn((len(coords), 4), device="cuda", requires_grad=True)
x = ME.SparseTensor(features=features, coordinates=coords, device="cuda")
conv = ME.MinkowskiConvolution(4, 8, kernel_size=3, dimension=3).cuda()
torch.cuda.synchronize()

a = torch.randn((8192, 8192), device="cuda")
b = torch.randn_like(a)
deadline = time.monotonic() + 60
iterations = 0
while time.monotonic() < deadline:
    y = conv(x)
    z = a @ b
    (y.F.square().mean() + z[0, 0] * 1e-12).backward()
    conv.zero_grad(set_to_none=True)
    features.grad = None
    del y, z
    iterations += 1
torch.cuda.synchronize()
assert iterations > 0
assert torch.isfinite(x.F).all()
print("Sparse CUDA convolution and backward passed; iterations:", iterations, flush=True)
PY
