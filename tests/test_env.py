"""The pinned stack imports together and the upstream MP-TCN runs on CPU."""

import torch
from lib.nn.models import MPTCN_DiffConvModel
from omegaconf import OmegaConf


def test_mptcn_forward():
    batch, window, horizon, nodes, channels = 2, 24, 24, 5, 2
    hparams = OmegaConf.to_container(OmegaConf.load("peakweather/config/model/mptcn.yaml")).get(
        "model"
    )
    model = MPTCN_DiffConvModel(
        input_size=channels,
        horizon=horizon,
        n_nodes=nodes,
        output_size=channels,
        exog_size=3,
        **hparams["hparams"],
    )
    ring = torch.arange(nodes)
    edge_index = torch.stack([ring, ring.roll(1)])
    out = model(
        torch.randn(batch, window, nodes, channels),
        edge_index,
        torch.ones(nodes),
        u=torch.randn(batch, window, nodes, 3),
    )
    out = out[0] if isinstance(out, tuple) else out
    assert out.shape[-3:] == (horizon, nodes, channels)
    assert torch.isfinite(out).all()
