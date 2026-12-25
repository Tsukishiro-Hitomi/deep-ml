import torch

def batchnorm2d(x, gamma, beta, eps=1e-5):
    # TODO: training-mode batchnorm2d
    N, _, _, _ = x.shape
    mean = torch.mean(x, (0, 2, 3), keepdim=True)
    var = torch.mean((x - mean) ** 2, (0, 2, 3), keepdim=True)
    x_bar  = (x - mean) / torch.sqrt(var + eps)
    return x_bar * gamma[None, :, None, None] + beta[None, :, None, None]
