import torch

from streaming.finetune import PARTS, freeze_except


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.ModuleDict(
            {
                "emb": torch.nn.ModuleDict({"emb": torch.nn.Linear(2, 3)}),
                "decoder": torch.nn.ModuleDict({"readout": torch.nn.Linear(3, 4)}),
                "gnns": torch.nn.ModuleDict({"0": torch.nn.Linear(3, 3)}),
            }
        )


def test_only_the_chosen_parts_train():
    net = Tiny()
    n = freeze_except(net, ["embeddings"])
    trainable = {k for k, p in net.named_parameters() if p.requires_grad}
    assert trainable == {"model.emb.emb.weight", "model.emb.emb.bias"}
    assert n == 2 * 3 + 3
    freeze_except(net, ["decoder"])
    trainable = {k for k, p in net.named_parameters() if p.requires_grad}
    assert trainable == {"model.decoder.readout.weight", "model.decoder.readout.bias"}


def test_parts_cover_checkpoint_names():
    for prefixes in PARTS.values():
        assert all(p.endswith(".") for p in prefixes)
