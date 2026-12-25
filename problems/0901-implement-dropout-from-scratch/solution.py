import torch

def dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    # TODO: implement inverted dropout
    if training:
        assert 0 <= p and p < 1
        mask = torch.rand_like(x) < p
        x[mask] = .0
        x /= (1 - p)
    return x
