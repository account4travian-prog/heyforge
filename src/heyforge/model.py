"""The wake word network: microWakeWord's MixedNet, in PyTorch.

Two views of the same weights:

* MixedNet: the whole-window model used for training. Input float features
  [batch, 40, frames, 1] (NCHW: the 40 feature channels are the conv
  channels, time is H), frames = WINDOW_FRAMES (203, about 2 s). Every conv
  is 'valid' in time, so exactly FINAL_FRAMES (17) steps reach the classifier.
* StreamingMixedNet: the 30 ms step the device runs. Input the newest 3
  feature frames and six state tensors (each layer's recent history), output
  the wake probability and the next states. Its graph (cat, slice, conv,
  depthwise conv, flatten, linear, sigmoid) lowers to one ESP-NN delegate.

Running the streaming step over a window gives the same probability as the
whole-window model on the last WINDOW_FRAMES frames (tests check this).
"""
from __future__ import annotations

import torch
from torch import nn

from . import contract

FEATURES = contract.FEATURES
STRIDE = contract.STRIDE
K0 = contract.FIRST_CONV_KERNEL
C0 = contract.FIRST_CONV_FILTERS
BLOCK_KERNELS = contract.MIXCONV_KERNELS
BLOCK_FILTERS = contract.POINTWISE_FILTERS
FINAL_FRAMES = contract.STATE_LENGTHS[-1] + 1                     # 17 steps into the classifier
STEPS_DROPPED = sum(max(k) - 1 for k in BLOCK_KERNELS)            # 50
WINDOW_STEPS = FINAL_FRAMES + STEPS_DROPPED                        # 67 first-conv outputs
WINDOW_FRAMES = (WINDOW_STEPS - 1) * STRIDE + K0                   # 203 feature frames


def _split(channels: int, parts: int) -> list[int]:
    base = channels // parts
    sizes = [base] * parts
    sizes[0] += channels - base * parts
    return sizes


class MixConv(nn.Module):
    """Depthwise convs over time, the channels split between kernel sizes.
    Valid in time; outputs aligned at the end (the newest step)."""

    def __init__(self, channels: int, kernels: tuple[int, ...]):
        super().__init__()
        self.kernels = tuple(kernels)
        self.sizes = _split(channels, len(kernels))
        self.convs = nn.ModuleList(
            nn.Conv2d(c, c, (k, 1), groups=c, bias=True) for c, k in zip(self.sizes, self.kernels))
        self.drop = max(self.kernels) - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs, start = [], 0
        n = x.shape[2] - self.drop
        for c, conv in zip(self.sizes, self.convs):
            y = conv(x[:, start:start + c])
            outs.append(y[:, :, y.shape[2] - n:])
            start += c
        return torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]


class Block(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernels: tuple[int, ...]):
        super().__init__()
        self.mix = MixConv(in_ch, kernels)
        self.point = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.point(self.mix(x))))


class MixedNet(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.first = nn.Conv2d(FEATURES, C0, (K0, 1), stride=(STRIDE, 1), bias=True)
        self.relu = nn.ReLU()
        blocks, ch = [], C0
        for out_ch, kernels in zip(BLOCK_FILTERS, BLOCK_KERNELS):
            blocks.append(Block(ch, out_ch, kernels))
            ch = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(ch * FINAL_FRAMES, 1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 40, frames, 1] with frames = WINDOW_FRAMES (or longer: the
        result then has one logit per extra 3 frames, newest last)."""
        y = self.relu(self.first(x))
        for b in self.blocks:
            y = b(y)
        # Slide the 17-step classifier over the remaining steps.
        steps = y.shape[2] - FINAL_FRAMES + 1
        windows = y.unfold(2, FINAL_FRAMES, 1)                 # [B, C, steps, 1, 17]
        windows = windows[:, :, :, 0, :].permute(0, 2, 1, 3)   # [B, steps, C, 17]
        flat = windows.reshape(y.shape[0], steps, -1)          # channel-major, as the device flattens
        return self.fc(self.dropout(flat)).squeeze(-1)         # [B, steps]

    def forward(self, x):
        return torch.sigmoid(self.logits(x))


def fold_bn(conv_weight: torch.Tensor, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv_weight * scale.reshape(-1, 1, 1, 1)
    b = bn.bias - bn.running_mean * scale
    return w, b


class StreamingMixedNet(nn.Module):
    """One device step. forward(x, h0..h5) -> (p, h0'..h5'), all float; the
    quantizer turns it into the int8 program."""

    def __init__(self, net: MixedNet):
        super().__init__()
        net = net.eval()
        self.first = nn.Conv2d(FEATURES, C0, (K0, 1), bias=True)
        self.first.load_state_dict(net.first.state_dict())
        self.relu = nn.ReLU()
        self.mix = nn.ModuleList()
        self.point = nn.ModuleList()
        self.kernels, self.sizes = [], []
        for b in net.blocks:
            convs = nn.ModuleList()
            for c, k, src in zip(b.mix.sizes, b.mix.kernels, b.mix.convs):
                conv = nn.Conv2d(c, c, (k, 1), groups=c, bias=True)
                conv.load_state_dict(src.state_dict())
                convs.append(conv)
            self.mix.append(convs)
            self.kernels.append(b.mix.kernels)
            self.sizes.append(b.mix.sizes)
            w, bias = fold_bn(b.point.weight.detach(), b.bn)
            point = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=True)
            with torch.no_grad():
                point.weight.copy_(w)
                point.bias.copy_(bias)
            self.point.append(point)
        self.fc = nn.Linear(net.fc.in_features, 1)
        self.fc.load_state_dict(net.fc.state_dict())

    def forward(self, x, h0, h1, h2, h3, h4, h5):
        buf = torch.cat([h0, x], dim=2)                       # [1, 40, 5, 1]
        n0 = buf[:, :, buf.shape[2] - (K0 - STRIDE):]
        y = self.relu(self.first(buf))                        # [1, 24, 1, 1]
        states_in = [h1, h2, h3, h4]
        states_out = [n0]
        for i in range(len(self.point)):
            buf = torch.cat([states_in[i], y], dim=2)
            states_out.append(buf[:, :, 1:])
            outs, start = [], 0
            for c, k, conv in zip(self.sizes[i], self.kernels[i], self.mix[i]):
                part = buf[:, start:start + c, buf.shape[2] - k:]
                outs.append(conv(part))
                start += c
            z = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]
            y = self.relu(self.point[i](z))
        buf = torch.cat([h5, y], dim=2)                       # [1, 32, 17, 1]
        states_out.append(buf[:, :, 1:])
        p = torch.sigmoid(self.fc(buf.reshape(1, -1)))
        return (p, *states_out)


def zero_states(dtype=torch.float32) -> list[torch.Tensor]:
    return [torch.zeros(1, c, l, 1, dtype=dtype)
            for c, l in zip(contract.STATE_CHANNELS, contract.STATE_LENGTHS)]
