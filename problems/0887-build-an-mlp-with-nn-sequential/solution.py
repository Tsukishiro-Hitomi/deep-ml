import torch
import torch.nn as nn

def build_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    # TODO: return a Sequential of Linear -> ReLU -> Linear
    linear1 = nn.Linear(in_dim, hidden_dim)
    linear2 = nn.Linear(hidden_dim, out_dim)
    activation = nn.ReLU()
    return nn.Sequential(linear1, activation, linear2)
