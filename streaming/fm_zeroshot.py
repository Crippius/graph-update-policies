"""Zero-shot forecasts of a newer foundation model for windows of the frozen model's stream.

"""

import argparse

import numpy as np
import torch
from tqdm import tqdm

from streaming.fm_data import CONTEXT, HORIZON, Stream

CHECKPOINTS = {
    "tirex2": "NX-AI/TiRex-2",
    "timesfm3": "google/timesfm-3.0-pytorch",
    "timestral": "mistralai/Timestral-209M",
}


def covariates(past, time, known):
    """Past covariates and, if `known`, the time features known over the horizon."""
    if known:
        return past, time
    return np.concatenate([past, time[..., :CONTEXT]], axis=1), None


def tirex2(checkpoint, known):
    from tirex2 import TimeseriesType, load_model

    # the fast kernels need an Ampere GPU or newer: a V100 (7.0) runs on the CPU
    cuda = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    model = load_model(checkpoint, device="cuda" if cuda else "cpu")

    def predict(target, past, time):
        past, future = covariates(past, time, known)
        series = [
            TimeseriesType(
                target=torch.from_numpy(target[i]),
                past_covariates=torch.from_numpy(np.ascontiguousarray(past[i])),
                future_covariates=None if future is None else torch.from_numpy(future[i]),
            )
            for i in range(len(target))
        ]
        out = model.forecast(series, prediction_length=HORIZON, output_type="numpy")
        return np.stack([o[:, 4, :] for o in out]).transpose(0, 2, 1)  # index 4: the median

    return predict


def timesfm3(checkpoint, known):
    from timesfm import TimesFM3Forecaster

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TimesFM3Forecaster.from_pretrained(checkpoint, device=device)

    def predict(target, past, time):
        past, future = covariates(past, time, known)
        out = model.predict_batch(
            contexts=list(target),
            horizon=HORIZON,
            past_only_covariates=list(past),
            past_future_covariates=None if future is None else list(future),
        )
        return np.stack([o.forecast for o in out]).transpose(0, 2, 1)

    return predict


def timestral(checkpoint, known):
    from timestral import TimestralForecaster

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TimestralForecaster.from_pretrained(checkpoint, device=device)

    def predict(target, past, time):
        past, future = covariates(past, time, known)
        out = model.forecast(
            target, prediction_length=HORIZON, past_covariates=past, known_covariates=future
        )
        return torch.as_tensor(out.median).cpu().numpy().transpose(0, 2, 1)

    return predict


MODELS = {"tirex2": tirex2, "timesfm3": timesfm3, "timestral": timestral}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("frozen", help="file of streaming.predict, which gives the windows")
    parser.add_argument("out")
    parser.add_argument("--checkpoint", help="Hugging Face id or folder (default: see CHECKPOINTS)")
    parser.add_argument("--known-time", action="store_true", help="time features known ahead")
    parser.add_argument("--stride", type=int, default=11, help="forecast every n-th window")
    parser.add_argument("--batch-size", type=int, default=256, help="windows per call")
    parser.add_argument("--windows", type=int, help="only the first n windows (local check)")
    parser.add_argument("--stations", type=int, help="only the first n stations (local check)")
    parser.add_argument("--years", type=int, nargs="+", help="load fewer years (local check)")
    args = parser.parse_args()

    stream = Stream(args.frozen, args.stride, args.windows, args.years)
    predict = MODELS[args.model](args.checkpoint or CHECKPOINTS[args.model], args.known_time)

    n = len(stream.start)
    uv = np.zeros((n, HORIZON, stream.n_stations, 2), np.float16)
    for s in tqdm(range(args.stations or stream.n_stations), desc="stations"):
        if not stream.active(s):
            continue
        target, past = stream.station(s)
        for i in range(0, n, args.batch_size):
            part = slice(i, i + args.batch_size)
            uv[part, :, s] = predict(target[part], past[part], stream.time[part])
    stream.finish(uv, args.out)


if __name__ == "__main__":
    main()
