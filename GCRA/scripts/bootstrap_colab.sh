#!/usr/bin/env bash
set -euo pipefail
PREFIX=/content/miniconda
DRIVE=/content/drive/MyDrive/GCRA
mkdir -p "$DRIVE"
if [ ! -x "$PREFIX/bin/conda" ]; then
  curl -fL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "$PREFIX"
fi
export CONDA_PLUGINS_AUTO_ACCEPT_TOS=true
if [ ! -x "$PREFIX/envs/gcra/bin/python" ]; then
  "$PREFIX/bin/conda" create -y -n gcra --override-channels -c conda-forge python=3.10 pip numpy=1.24.4
fi
PY="$PREFIX/envs/gcra/bin/python"
"$PREFIX/bin/conda" install -y -n gcra --override-channels -c conda-forge 'setuptools<70' wheel --force-reinstall
"$PY" -m pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
"$PY" -m pip install numpy==1.24.4 scipy==1.10.1 scikit-learn==1.3.2 PyYAML==6.0.2 tqdm==4.66.5 pytorch-lightning==1.9.5 torchmetrics==0.11.4 open3d==0.18.0 wandb==0.16.6 remotezip==0.12.3 conda-pack
"$PY" -c 'import torch,numpy,scipy,open3d,pytorch_lightning; print(torch.__version__, torch.version.cuda)'
"$PREFIX/envs/gcra/bin/conda-pack" -p "$PREFIX/envs/gcra" -o /content/gcra-base.tar.gz --force
cp /content/gcra-base.tar.gz "$DRIVE/gcra-base.tar.gz.part"
mv "$DRIVE/gcra-base.tar.gz.part" "$DRIVE/gcra-base.tar.gz"
echo BASE ENVIRONMENT SAVED
