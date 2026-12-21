"""Save a frozen checkpoint's forecasts over its whole test period."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from experiments import run_wind_prediction as upstream
from lib.metrics.functional.crps import energy_score
from omegaconf import OmegaConf


class Dumper:
    """Stands in for the Lightning Trainer: `run` calls only `test` when a checkpoint is given."""

    def __init__(self, out, samples, batches, until=None):
        self.out, self.samples, self.batches, self.until = out, samples, batches, until

    def test(self, predictor, dataloaders):
        subset = dataloaders.dataset  # the test split, in time order
        data = subset.dataset
        steps = data.get_horizon_indices(torch.as_tensor(subset.indices)).numpy()  # [T, H]
        start = steps[:, 0]
        limit = len(start)
        if self.until:
            limit = int((data.index.values[start] < np.datetime64(self.until)).sum())
        target = data.target.numpy().astype(np.float32)  # [steps, nodes, (u, v)], original units
        mask = data.mask.numpy()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        predictor.to(device).eval()
        torch.manual_seed(0)

        forecasts = {"uv": [], "speed": [], "es": []}
        done = 0
        with torch.no_grad():
            for i, batch in enumerate(dataloaders):
                if i == self.batches or done >= limit:
                    break
                batch = batch.to(device)
                samples = predictor.predict_batch(
                    batch, force_mc_samples=True, mc_samples=self.samples
                )
                # guards against windows and time stamps getting out of step
                expected = target[steps[done : done + batch.y.shape[0]]]
                assert np.allclose(batch.y.cpu().numpy(), expected), "windows are misaligned"
                done += batch.y.shape[0]

                forecasts["uv"].append(samples.median(0).values.half().cpu().numpy())
                speed = samples.norm(dim=-1).median(0).values
                forecasts["speed"].append(speed.half().cpu().numpy())
                # one horizon step at a time: the pairwise term is large
                es = [energy_score(samples[:, :, h], batch.y[:, h]) for h in range(steps.shape[1])]
                forecasts["es"].append(torch.stack(es, 1).half().cpu().numpy())

        done = min(done, limit)
        forecasts = {k: np.concatenate(v)[:done] for k, v in forecasts.items()}
        start = start[:done]
        first = start[0] - 1  # keep the last input of the first window, for persistence
        out = {
            "times": data.index.values[first:],
            "y": target[first:],
            "mask": mask[first:],
            "start": start - first,  # position in `y` of each window's first target
            **forecasts,
        }
        report(out)
        Path(self.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.out, **out)
        print(f"wrote {self.out}: {done} windows")


def report(d):
    """Overall errors, to compare with test_smae, test_speed_smae and test_ens of the training."""
    horizon = d["uv"].shape[1]
    velocity = speed = es = n_velocity = n_station = 0.0
    for i in range(0, len(d["start"]), 1000):
        steps = d["start"][i : i + 1000, None] + np.arange(horizon)
        y, mask = d["y"][steps], d["mask"][steps]
        both = mask.all(-1)
        velocity += (np.abs(d["uv"][i : i + 1000] - y) * mask).sum(dtype=np.float64)
        speed_error = np.abs(d["speed"][i : i + 1000] - np.linalg.norm(y, axis=-1))
        speed += speed_error[both].sum(dtype=np.float64)
        es += d["es"][i : i + 1000][both].sum(dtype=np.float64)
        n_velocity += mask.sum()
        n_station += both.sum()
    print(
        f"velocity MAE {velocity / n_velocity:.3f}  speed MAE {speed / n_station:.3f}  "
        f"Energy Score {es / n_station:.3f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("out")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batches", type=int, help="stop early (local check)")
    parser.add_argument("--until", help="forecast only windows starting before this date")
    parser.add_argument("--years", type=int, nargs="+", help="load fewer years (local check)")
    args = parser.parse_args()

    (checkpoint,) = args.checkpoint_dir.glob("*.ckpt")
    cfg = OmegaConf.load(args.checkpoint_dir / "config.yaml")
    cfg.load_model_path = str(checkpoint)
    cfg.full_test_set = True  # the checkpoint's config may have switched it off
    cfg.batch_size = args.batch_size
    cfg.logger.name = "csv"
    cfg.dataset.hparams.root = os.path.join(os.environ.get("DATA_DIR", "data"), "v020")
    cfg.run.dir = os.path.dirname(os.path.abspath(args.out))
    if args.years:
        cfg.dataset.hparams.years = args.years

    upstream.Trainer = lambda **_: Dumper(args.out, args.samples, args.batches, args.until)
    upstream.maybe_set_summary_metrics = lambda *_: None
    upstream.run(cfg)


if __name__ == "__main__":
    main()
