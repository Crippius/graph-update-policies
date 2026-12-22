"""One update of a policy: train on all labelled data before a date, starting from a checkpoint."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from experiments import run_wind_prediction as upstream
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from tsl.data import SpatioTemporalDataModule

# Parameter name prefixes (of the MP-TCN+ checkpoint) for the parts that can be trained alone.
PARTS = {
    "embeddings": ("model.emb.",),
    "decoder": ("model.decoder.", "model.sample_decoder."),
}


def freeze_except(model, parts):
    """Stops training every parameter outside the given parts; returns the trainable count."""
    prefixes = tuple(p for part in parts for p in PARTS[part])
    n = 0
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(prefixes)
        n += param.numel() * param.requires_grad
    return n


class FineTuneTrainer(Trainer):
    """A Lightning Trainer that loads the starting weights right before training."""

    def __init__(self, *args, init=None, only=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.init = init
        self.only = only
        self.trainable = None

    def fit(self, model, *args, **kwargs):
        if self.init:
            model.load_model(self.init)
        if self.only:
            self.trainable = freeze_except(model, self.only)
        return super().fit(model, *args, **kwargs)


class RecentDataModule(SpatioTemporalDataModule):
    """Trains only on windows starting at or after `recent_from`.

    The input scaling is still fitted on the full training split, as without the restriction, so
    that variants differ only in the data the weights are trained on.
    """

    recent_from = None

    def setup(self, stage=None):
        super().setup(stage)
        if self.recent_from is not None:
            data, indices = self.torch_dataset, np.asarray(self.trainset.indices)
            starts = data.index.values[data.indices[indices].numpy()]
            self._trainset = type(self._trainset)(data, indices[starts >= self.recent_from])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint_dir", type=Path, help="checkpoint to start from")
    parser.add_argument("date", help="update time, YYYY-MM-DD")
    parser.add_argument("out", type=Path)
    parser.add_argument("--scratch", action="store_true", help="retrain from scratch instead")
    parser.add_argument("--lr", type=float, default=1e-4, help="fine-tuning learning rate")
    parser.add_argument("--epochs", type=int, default=20, help="fine-tuning, at most")
    parser.add_argument("--patience", type=int, default=5, help="fine-tuning early stopping")
    parser.add_argument(
        "--only", nargs="+", choices=PARTS, help="train only these parts, freezing the rest"
    )
    parser.add_argument("--train-batches", type=int)
    parser.add_argument(
        "--recent-years", type=int, help="train only on windows from this many years before"
    )
    parser.add_argument("--eval-samples", type=int, help="validation samples (local check)")
    parser.add_argument("--years", type=int, nargs="+", help="load fewer years (local check)")
    args = parser.parse_args()

    (checkpoint,) = args.checkpoint_dir.glob("*.ckpt")
    cfg = OmegaConf.load(args.checkpoint_dir / "config.yaml")
    year, month, day = (int(x) for x in args.date.split("-"))
    cfg.dataset.splitting.first_test_step = [year, month, day]
    cfg.dataset.splitting.first_val_step = [year - 1, month, day]
    cfg.load_model_path = None
    cfg.full_test_set = False  # forecasting is done afterwards by streaming.predict
    cfg.logger.name = "csv"
    cfg.dataset.hparams.root = os.path.join(os.environ.get("DATA_DIR", "data"), "v020")
    cfg.run.dir = str(args.out.resolve())
    if not args.scratch:
        cfg.optimizer.hparams.lr = args.lr
        cfg.epochs = args.epochs
        cfg.patience = args.patience
    if args.train_batches:
        cfg.train_batches = args.train_batches
    if args.eval_samples:
        cfg.sampling.mc_samples_eval = args.eval_samples
    if args.years:
        cfg.dataset.hparams.years = args.years

    args.out.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, args.out / "config.yaml")

    trainers = []

    def make_trainer(**kwargs):
        init = None if args.scratch else str(checkpoint)
        trainers.append(FineTuneTrainer(init=init, only=args.only, **kwargs))
        return trainers[0]

    if args.recent_years:
        RecentDataModule.recent_from = np.datetime64(
            f"{year - args.recent_years:04d}-{month:02d}-{day:02d}"
        )
        upstream.SpatioTemporalDataModule = RecentDataModule
    upstream.Trainer = make_trainer
    upstream.maybe_set_summary_metrics = lambda *_: None
    t0 = time.time()
    upstream.run(cfg)
    seconds = time.time() - t0
    info = {"date": args.date, "seconds": seconds, "epochs": trainers[0].current_epoch}
    if args.only:
        info["trainable"] = trainers[0].trainable
    (args.out / "update.json").write_text(json.dumps(info))
    print(f"update at {args.date}: {info}")


if __name__ == "__main__":
    main()
