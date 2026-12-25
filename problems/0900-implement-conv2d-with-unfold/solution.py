import torch
import torch.nn.functional as F

def conv2d_via_unfold(x, W, b, stride=1, padding=0):
    # TODO: implement conv2d using F.unfold + matmul
    N, _, H_in, W_in = x.shape
    Cout, _, kH, kW = W.shape

    # y: (N, C_in * kH * kW, L) -> (N, L, C_in * kH * kW)
    y = F.unfold(x, (kH, kW), stride=stride, padding=padding).transpose(-1, -2)
    # w: (C_out, C_in, kH, kW) -> (C_out, C_in * kH * kW)
    w_flattened = W.flatten(1)
    # (N, L, C_out)
    output = y @ w_flattened.T + b
    
    h_out = (H_in + 2 * padding - kH) // stride + 1
    w_out = (W_in + 2 * padding - kW) // stride + 1

    output = output.transpose(-1, -2)
    output = output.reshape(N, Cout, h_out, w_out)
    return output

