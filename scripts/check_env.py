"""Print versions and run the compiled ops the models need. Fails without a working GPU."""

import sys

import torch
import torch_geometric
from torch_scatter import scatter
from torch_sparse import SparseTensor

print(f"python {sys.version.split()[0]}  torch {torch.__version__}  CUDA {torch.version.cuda}")
print(f"torch_geometric {torch_geometric.__version__}")

if not torch.cuda.is_available():
    sys.exit("No GPU visible. On Iris, run this inside a GPU job (si-gpu).")

print(f"GPU: {torch.cuda.get_device_name()}  arches in this build: {torch.cuda.get_arch_list()}")

x = torch.randn(4, 8, device="cuda")
index = torch.tensor([0, 1, 0, 1], device="cuda")
adj = SparseTensor(row=index, col=index.flip(0), sparse_sizes=(4, 4))
scatter(x, index, dim=0)
adj.matmul(x)
torch.nn.Conv1d(4, 4, 3).cuda()(x.unsqueeze(0))
print("GPU ops OK")
