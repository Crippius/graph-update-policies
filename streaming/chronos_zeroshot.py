"""Zero-shot Chronos-2 forecasts for windows of the frozen model's stream.
"""

import argparse

import numpy as np
import torch
from chronos import BaseChronosPipeline
from tqdm import tqdm

from streaming.fm_data import CONTEXT, HORIZON, Stream


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frozen", help="file of streaming.predict, which gives the windows")
    parser.add_argument("out")
    parser.add_argument("--stride", type=int, default=11, help="forecast every n-th window")
    parser.add_argument("--windows", type=int, help="only the first n windows (local check)")
    parser.add_argument("--stations", type=int, help="only the first n stations (local check)")
    parser.add_argument("--years", type=int, nargs="+", help="load fewer years (local check)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--model", default="amazon/chronos-2", help="Hugging Face id or folder")
    args = parser.parse_args()

    stream = Stream(args.frozen, args.stride, args.windows, args.years)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = BaseChronosPipeline.from_pretrained(args.model, device_map=device)

    n = len(stream.start)
    uv = np.zeros((n, HORIZON, stream.n_stations, 2), np.float16)
    for s in tqdm(range(args.stations or stream.n_stations), desc="stations"):
        if not stream.active(s):
            continue
        target, past = stream.station(s)
        time = stream.time[:, :, :CONTEXT]  # as in the paper, the time features are past only
        inputs = [
            {
                "target": torch.from_numpy(target[i]),
                "past_covariates": {
                    f"param_{name}": torch.from_numpy(past[i, j])
                    for j, name in enumerate(stream.covariate_names)
                }
                | {name: torch.from_numpy(time[i, j]) for j, name in enumerate(stream.time_names)},
            }
            for i in range(n)
        ]
        quantiles, _ = pipeline.predict_quantiles(
            inputs, prediction_length=HORIZON, quantile_levels=[0.5], batch_size=args.batch_size
        )
        median = torch.stack(quantiles)[..., 0].transpose(-1, -2)  # [n, horizon, 2]
        uv[:, :, s] = median.float().cpu().numpy()
    stream.finish(uv, args.out)


if __name__ == "__main__":
    main()
