# Build and validate the GCRA cluster environment

This procedure builds a new, commit-named Apptainer image in a CPU Slurm job,
then checks it in a short RTX 3090 GPU job. It does not change the GCRA model,
checkpoint, pose inputs, or baseline results. It only prepares and validates
the software environment; it is not evidence of a GCRA metric improvement.

## Fixed environment

- Ubuntu 20.04 with NVIDIA CUDA toolkit 11.7.1 and cuDNN 8 development headers.
- Python 3.10; PyTorch 1.13.1 and CUDA runtime 11.7; NumPy 1.24.4; SciPy 1.10.1.
- MinkowskiEngine 0.5.4, built from its PyPI source archive after the same
  CUDA/PyTorch compatibility edits used by the Colab bootstrap.
- CUDA code compiled for `sm_86`, matching the RTX 3090 on `gpu2` and A40.

The official PyTorch installation matrix lists the 1.13.1/cu117 package set.
MinkowskiEngine's installation notes require compiling against the same CUDA
version as PyTorch. The image is therefore built from a CUDA 11.7 development
base rather than the cluster's PyTorch 2.8/CUDA 12.8 image. This first build is
purposefully restricted to the known RTX 3090/A40 architecture; it is not
compiled for the L40S.

## One-time setup from the Mac Terminal

SSH to the cluster, then run these commands on the login node. They only clone
the code and submit jobs; the container build and Python work run under Slurm.

```bash
ssh tosinricca@login.dei.unipd.it
mkdir -p "$HOME/GCRA"/{logs,results,containers,scripts}
quota -s
df -h "$HOME" /ext
sinfo -o "%P %D %G %N"
git clone --single-branch --branch fix/temporal-tta-reliability \
  https://github.com/riccardo-5/GCRA-ConfidencePropagation.git \
  "$HOME/GCRA/repo"
cd "$HOME/GCRA/repo"
git rev-parse --short=12 HEAD
```

Check that persistent home storage can hold the finished SIF (several GB) and
that `/ext` is writable for temporary build files. Do not copy the SIF to `/ext`:
that location is temporary scratch. If the repository directory already exists,
update it with `git -C "$HOME/GCRA/repo" fetch origin` and
`git -C "$HOME/GCRA/repo" checkout --detach <reviewed-commit>` rather than
cloning over it.

## Build on a CPU Slurm allocation

```bash
cd "$HOME/GCRA/repo"
sbatch --output="$HOME/GCRA/logs/%x-%j.out" cluster/build_engine_cpu.slurm
squeue -u "$USER"
```

When the job completes, verify its exit state and artifact:

```bash
sacct -X -j JOB_ID --format=JobID,State,ExitCode,Elapsed,AllocCPUS,MaxRSS
tail -80 "$HOME/GCRA/logs/gcra-me-build-JOB_ID.out"
sha256sum -c "$HOME/GCRA/containers/gcra-torch1131-cu117-me054-COMMIT.sif.sha256"
```

Replace `JOB_ID` and `COMMIT` with the values printed by Slurm and
`git rev-parse --short=12 HEAD`. Keep logs and the SIF in `$HOME/GCRA`; the
build script removes its temporary `/ext/$USER` directories after completion.

## GPU smoke validation

Only after the build job succeeds, submit the GPU check. It requests the known
RTX 3090 node `gpu2`, verifies CUDA visibility and a forward/backward sparse
convolution, and records the result in the Slurm log.

```bash
cd "$HOME/GCRA/repo"
sbatch --output="$HOME/GCRA/logs/%x-%j.out" cluster/smoke_engine_gpu.slurm
squeue -u "$USER"
```

Inspect the job with `sacct` and its log as above. A successful CPU build alone
does not validate CUDA execution. A successful smoke test validates only the
container and the sparse CUDA operator, not GCRA inference or pose accuracy.

## Failure handling

- On `sinfo`, `quota`, or writable-scratch errors, stop before submitting the
  build and resolve the storage/partition issue first.
- If `apptainer build --fakeroot` fails, retain the Slurm log and report the
  exact failing phase. Do not run compilation on the login node.
- If package import passes but the GPU smoke fails, retain the SIF and logs;
  do not use it for the GCRA run until the CUDA error is diagnosed.
- Each SIF is named for the repository commit used to build it and gets a
  SHA-256 sidecar. A later source commit produces a separate image filename.
