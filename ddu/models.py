"""ResNet-18 for 32x32 CIFAR images (and 28x28 MNIST images, for Claim 3), following the official DDU code
(github.com/omegafragger/DDU, net/resnet.py and net/spectral_normalization/).

DDU constrains the feature extractor so feature-space distances are meaningful:
residual connections stop features collapsing, and spectral normalisation (SN)
bounds how much the features can stretch.

As in the official code:
  * 3x3 convolutions: soft SN of the convolution *operator*, estimated by power
    iteration with conv2d / conv_transpose2d at the layer's real input size
    (spectral_norm_conv_inplace.py; Gouk et al.). W <- W / (max(1, sigma / coeff) + 1e-5)
  * 1x1 convolutions: soft SN of the reshaped weight matrix (spectral_norm_fc.py).
    W <- W / max(1, sigma / coeff)
  * BatchNorm layers and the final linear layer are NOT normalised.
  * mod=True ("-mod" in their code): LeakyReLU (slope 0.01) and parameter-free
    average-pool + zero-pad shortcuts instead of 1x1 convolution shortcuts.
    Their README trains DDU with "-sn -mod --coeff 3.0".
  * Power iteration runs only in training mode, one step per forward pass.

MNIST (in_channels=1, input_size=28): as the official `mnist=True` branch, the first conv takes
one channel and the spectral norms are computed for 28x28 inputs, so the stages see 28, 28, 14, 7
pixels and the last stage outputs 4x4 (7 -> 4 with stride 2). Sizes are rounded up after a
stride, as in the official _make_layer (math.ceil); for CIFAR-10 every size is even, so this
changes nothing there.

residual=False (not in the paper or the official code) removes every shortcut, to test whether the
residual connections are what makes SN unnecessary (Claim 2). With mod=True the shortcuts have no
parameters, so the network keeps exactly the same weights and initialisation without them.

Known deviation: the paper's CIFAR-10 model is WideResNet-28-10 (their README's
command uses --model wide_resnet). We use their ResNet-18 to save compute.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize


class SoftSpectralNormMatrix(nn.Module):
    """Parametrization for 1x1 convs: spectral norm of the weight reshaped to (out, -1)."""

    def __init__(self, weight: torch.Tensor, coeff: float, n_power_iterations: int = 1, eps: float = 1e-12):
        super().__init__()
        w = weight.detach().flatten(1)
        self.coeff, self.n_power_iterations, self.eps = coeff, n_power_iterations, eps
        self.register_buffer("_u", F.normalize(w.new_empty(w.shape[0]).normal_(0, 1), dim=0, eps=eps))
        self.register_buffer("_v", F.normalize(w.new_empty(w.shape[1]).normal_(0, 1), dim=0, eps=eps))
        self._power_iteration(w, 15)

    @torch.no_grad()
    def _power_iteration(self, w: torch.Tensor, n: int) -> None:
        for _ in range(n):
            self._v.copy_(F.normalize(torch.mv(w.t(), self._u), dim=0, eps=self.eps))
            self._u.copy_(F.normalize(torch.mv(w, self._v), dim=0, eps=self.eps))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=weight.device.type, enabled=False):
            w = weight.float().flatten(1)
            if self.training:
                self._power_iteration(w.detach(), self.n_power_iterations)
            sigma = torch.dot(self._u.clone(), torch.mv(w, self._v.clone()))
            factor = torch.clamp(sigma / self.coeff, min=1.0)
        return weight / factor.to(weight.dtype)


class SoftSpectralNormConv(nn.Module):
    """Parametrization for 3x3 convs: spectral norm of the convolution as a linear map on
    inputs of shape (in_c, input_size, input_size)."""

    def __init__(self, weight: torch.Tensor, coeff: float, input_size: int, stride: int, padding: int,
                 n_power_iterations: int = 1, eps: float = 1e-12):
        super().__init__()
        self.coeff, self.n_power_iterations, self.eps = coeff, n_power_iterations, eps
        self.stride, self.padding = stride, padding
        self.input_shape = (1, weight.shape[1], input_size, input_size)
        with torch.no_grad():
            out = F.conv2d(weight.new_zeros(self.input_shape), weight, stride=stride, padding=padding)
        self.out_shape = tuple(out.shape)
        # Same rule as the official code: makes conv_transpose2d return the input size.
        self.output_padding = (1 - input_size % 2) if stride > 1 else 0
        n_in, n_out = int(torch.Size(self.input_shape).numel()), int(out.numel())
        self.register_buffer("_u", F.normalize(weight.new_empty(n_out).normal_(0, 1), dim=0, eps=eps))
        self.register_buffer("_v", F.normalize(weight.new_empty(n_in).normal_(0, 1), dim=0, eps=eps))
        self._power_iteration(weight.detach().float(), 15)

    def _conv(self, x, w):
        return F.conv2d(x, w, stride=self.stride, padding=self.padding)

    @torch.no_grad()
    def _power_iteration(self, w: torch.Tensor, n: int) -> None:
        for _ in range(n):
            v = F.conv_transpose2d(self._u.view(self.out_shape), w, stride=self.stride, padding=self.padding,
                                   output_padding=self.output_padding)
            self._v.copy_(F.normalize(v.flatten(), dim=0, eps=self.eps))
            u = self._conv(self._v.view(self.input_shape), w)
            self._u.copy_(F.normalize(u.flatten(), dim=0, eps=self.eps))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=weight.device.type, enabled=False):
            w = weight.float()
            if self.training:
                self._power_iteration(w.detach(), self.n_power_iterations)
            u, v = self._u.clone(), self._v.clone()
            sigma = torch.dot(u, self._conv(v.view(self.input_shape), w).flatten())
            factor = torch.clamp(sigma / self.coeff, min=1.0)
        return weight / (factor + 1e-5).to(weight.dtype)


def make_conv(in_c: int, out_c: int, kernel_size: int, stride: int, input_size: int,
              spectral_norm: bool, coeff: float, n_power_iterations: int) -> nn.Conv2d:
    padding = 1 if kernel_size == 3 else 0
    conv = nn.Conv2d(in_c, out_c, kernel_size, stride=stride, padding=padding, bias=False)
    if spectral_norm:
        if kernel_size == 1:
            p = SoftSpectralNormMatrix(conv.weight, coeff, n_power_iterations)
        else:
            p = SoftSpectralNormConv(conv.weight, coeff, input_size, stride, padding, n_power_iterations)
        parametrize.register_parametrization(conv, "weight", p)
    return conv


class AvgPoolShortcut(nn.Module):
    """Parameter-free shortcut from the official code: strided average pool, then zero-pad channels."""

    def __init__(self, stride: int, in_c: int, out_c: int):
        super().__init__()
        self.stride, self.in_c, self.out_c = stride, in_c, out_c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] % 2 != 0:
            x = F.avg_pool2d(x, 1, self.stride)
        else:
            x = F.avg_pool2d(x, self.stride, self.stride)
        pad = x.new_zeros(x.shape[0], self.out_c - self.in_c, x.shape[2], x.shape[3])
        return torch.cat((x, pad), dim=1)


class BasicBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int, input_size: int, sn: dict, mod: bool,
                 residual: bool = True):
        super().__init__()
        self.residual = residual
        self.activation = F.leaky_relu if mod else F.relu
        self.conv1 = make_conv(in_planes, planes, 3, stride, input_size, **sn)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = make_conv(planes, planes, 3, 1, math.ceil(input_size / stride), **sn)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if residual and (stride != 1 or in_planes != planes):
            if mod:
                self.shortcut = AvgPoolShortcut(stride, in_planes, planes)
            else:
                self.shortcut = nn.Sequential(make_conv(in_planes, planes, 1, stride, input_size, **sn),
                                              nn.BatchNorm2d(planes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return self.activation(out)


class ResNet18(nn.Module):
    def __init__(self, num_classes: int = 10, spectral_norm: bool = False, mod: bool = False,
                 coeff: float = 3.0, n_power_iterations: int = 1, in_channels: int = 3, input_size: int = 32,
                 residual: bool = True):
        super().__init__()
        sn = dict(spectral_norm=spectral_norm, coeff=coeff, n_power_iterations=n_power_iterations)
        self.activation = F.leaky_relu if mod else F.relu
        self.conv1 = make_conv(in_channels, 64, 3, 1, input_size, **sn)
        self.bn1 = nn.BatchNorm2d(64)
        layers, in_planes, size = [], 64, input_size
        for planes, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:
            out_size = math.ceil(size / stride)
            layers.append(nn.Sequential(BasicBlock(in_planes, planes, stride, size, sn, mod, residual),
                                        BasicBlock(planes, planes, 1, out_size, sn, mod, residual)))
            in_planes, size = planes, out_size
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(512, num_classes)  # not spectrally normalised, as in the official code
        self.feature_dim = 512

    def features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(self.bn1(self.conv1(x)))
        out = self.layers(out)
        return F.adaptive_avg_pool2d(out, 1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(x))


def conv_operator_norm(conv: nn.Conv2d, input_size: int) -> float:
    """Exact spectral norm of a conv layer as a linear map, by building its matrix.
    Only practical for small layers; used in tests."""
    w = conv.weight.detach().float()
    n_in = w.shape[1] * input_size * input_size
    basis = torch.eye(n_in).view(n_in, w.shape[1], input_size, input_size)
    cols = F.conv2d(basis, w, stride=conv.stride, padding=conv.padding).flatten(1)  # (n_in, n_out)
    return torch.linalg.matrix_norm(cols, ord=2).item()
