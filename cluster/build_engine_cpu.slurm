#!/bin/bash
#SBATCH --job-name=gcra-me-build
#SBATCH --partition=allgroups
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00

set -euo pipefail

GCRA_ROOT="${GCRA_ROOT:-$HOME/GCRA}"
GCRA_REPO="${GCRA_REPO:-$GCRA_ROOT/repo}"
DEF="$GCRA_REPO/cluster/gcra.def"
CONTAINER_DIR="$GCRA_ROOT/containers"
COMMIT="$(git -C "$GCRA_REPO" rev-parse --short=12 HEAD)"
DEST="$CONTAINER_DIR/gcra-torch1131-cu117-me054-${COMMIT}.sif"

test -r "$DEF"
command -v apptainer >/dev/null
mkdir -p "$CONTAINER_DIR" "$GCRA_ROOT/logs"

# Keep unpacked build state in temporary cluster scratch. The finished SIF and
# its checksum are written to the user's persistent GCRA directory.
SCRATCH_BASE="${GCRA_SCRATCH:-/ext/$USER}"
mkdir -p "$SCRATCH_BASE"
export APPTAINER_TMPDIR="$SCRATCH_BASE/apptainer-${SLURM_JOB_ID:-manual}"
export APPTAINER_CACHEDIR="$SCRATCH_BASE/cache-${SLURM_JOB_ID:-manual}"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
trap 'rm -rf "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"' EXIT

export MAX_JOBS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$MAX_JOBS"
export OPENBLAS_NUM_THREADS=1

TMP_DEST="$DEST.tmp-${SLURM_JOB_ID:-manual}"
rm -f "$TMP_DEST"
echo "Building commit $COMMIT on $(hostname); CPUs=$MAX_JOBS"
apptainer build --fakeroot "$TMP_DEST" "$DEF"
apptainer exec "$TMP_DEST" python -c \
  'import torch, MinkowskiEngine as M; assert torch.__version__.startswith("1.13.1"); assert torch.version.cuda == "11.7"; assert M.__version__ == "0.5.4"; print(torch.__version__, torch.version.cuda, M.__version__)'
mv "$TMP_DEST" "$DEST"
sha256sum "$DEST" > "$DEST.sha256"
echo "Built $DEST"
