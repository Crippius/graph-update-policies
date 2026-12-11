# graph-update-policies

Update policies for graph-based spatiotemporal forecasters under delayed labels

## Setup

Needs Linux x86_64 and [uv](https://docs.astral.sh/uv/). Python 3.10 and all packages are installed by uv from `uv.lock`.

```bash
git submodule update --init
uv sync
uv run pytest
source scripts/slurm/env.sh && uv run python scripts/download_data.py
```

## Training

The model and training code are the PeakWeather authors' [repository](https://github.com/Graph-Machine-Learning-Group/peakweather-forecasting) (BSD-3), included unchanged as a git submodule in `peakweather`.

## Test setup

```bash
source scripts/slurm/env.sh
uv run python -m experiments.run_wind_prediction model=mptcn epochs=1 train_batches=2 \
    sampling.mc_samples_eval=2 sampling.mc_samples_test=2 dataset.hparams.root=$DATA_DIR/v020 \
    '+dataset.hparams.years=[2023,2024]'
```

## HPC Setup

First time, on a login node:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone --recurse-submodules https://github.com/Crippius/graph-update-policies.git && cd graph-update-policies
uv sync
source scripts/slurm/env.sh && uv run python scripts/download_data.py
```

Check the GPU from an interactive job (`si-gpu`):

```bash
uv run python scripts/check_env.py
```

Submit from the repo root:

```bash
sbatch scripts/slurm/train.sbatch model=mptcn
sbatch --array=0-2 scripts/slurm/train.sbatch model=mptcn
sbatch --constraint=volta32 scripts/slurm/train.sbatch model=mptcn
```
