"""Fair, comparable CIFAR-10 PyTorch architectures and analytical complexity tools.

Architectures (all targeting 3x32x32 RGB input, 10 output classes):
    1. MLP: Flatten(3072) -> Linear(3072,512) -> BN1d -> ReLU -> Dropout(0.2)
            -> Linear(512,256) -> BN1d -> ReLU -> Dropout(0.2) -> Linear(256,10)
    2. SmallCNN: 2 conv blocks (3->32, 32->64; 3x3 pad=1 + BN2d + ReLU + MaxPool2d(2))
                 -> AdaptiveAvgPool2d(1) -> Linear(64,10)
    3. MediumCNN: 3 conv blocks (3->64, 64->128, 128->256; two 3x3 conv+BN2d+ReLU
                  layers per block + MaxPool2d(2)) -> AdaptiveAvgPool2d(1) -> Linear(256,10)
    4. DeepCNN (ResNetCIFAR): 3x3 stem (3->32 + BN2d + ReLU) + 4 residual stages
                              [32, 64, 128, 256] with 2 BasicBlocks per stage
                              -> AdaptiveAvgPool2d(1) -> Linear(256,10)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class MLP(nn.Module):
    """3-layer Multi-Layer Perceptron baseline for flattened 3x32x32 CIFAR-10 images."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class SmallCNN(nn.Module):
    """Lightweight 2-block CNN for CIFAR-10."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class MediumCNN(nn.Module):
    """VGG-style 3-block CNN with two 3x3 conv layers per block."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.block1 = self._make_block(3, 64)
        self.block2 = self._make_block(64, 128)
        self.block3 = self._make_block(128, 256)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    @staticmethod
    def _make_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class BasicBlock(nn.Module):
    """Standard 2-layer 3x3 residual block with optional 1x1 projection shortcut."""

    expansion: int = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut: nn.Module
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return out


class ResNetCIFAR(nn.Module):
    """CIFAR-10 ResNet (DeepCNN) with 3x3 stem and 4 residual stages [32, 64, 128, 256]."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.in_channels = 32
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = self._make_stage(32, num_blocks=2, stride=1)
        self.stage2 = self._make_stage(64, num_blocks=2, stride=2)
        self.stage3 = self._make_stage(128, num_blocks=2, stride=2)
        self.stage4 = self._make_stage(256, num_blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def _make_stage(self, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(self.in_channels, out_channels, stride=stride)]
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(self.in_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


DeepCNN = ResNetCIFAR

MODEL_NAMES: tuple[str, ...] = ("MLP", "SmallCNN", "MediumCNN", "DeepCNN")

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "MLP": MLP,
    "SmallCNN": SmallCNN,
    "MediumCNN": MediumCNN,
    "DeepCNN": ResNetCIFAR,
    "ResNetCIFAR": ResNetCIFAR,
}


def build_model(name: str, num_classes: int = 10) -> nn.Module:
    """Instantiate one of the 4 benchmark models by name."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Expected one of {MODEL_NAMES}.")
    return MODEL_REGISTRY[name](num_classes=num_classes)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Return deterministic parameter count (total or trainable-only)."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module, include_buffers: bool = True) -> float:
    """Return in-memory model size in MiB (1024^2 bytes)."""
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    if include_buffers:
        total_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return total_bytes / (1024.0 ** 2)


def compute_flops_macs(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 32, 32),
) -> dict[str, Any]:
    """Compute analytical MACs and FLOPs via forward hooks on Conv2d, Linear, BN2d, BN1d.

    Conventions:
        - Conv2d: MACs = B * C_out * H_out * W_out * (C_in // groups) * K_h * K_w;
                  FLOPs = 2 * MACs (+ B * C_out * H_out * W_out if bias is not None).
        - Linear: MACs = B_eff * in_features * out_features;
                  FLOPs = 2 * MACs (+ B_eff * out_features if bias is not None).
        - BatchNorm1d / BatchNorm2d:
                  MACs-equivalent = numel * (2 if affine else 1)
                  [1 for (x - mean)*inv_std, 1 for gamma*x_norm + beta];
                  FLOPs = 2 * MACs-equivalent (4 FLOPs/elem if affine, 2 otherwise).
    """
    layer_records: list[dict[str, Any]] = []
    by_layer_type: dict[str, dict[str, int]] = {
        "Conv2d": {"count": 0, "macs": 0, "flops": 0},
        "Linear": {"count": 0, "macs": 0, "flops": 0},
        "BatchNorm2d": {"count": 0, "macs": 0, "flops": 0},
        "BatchNorm1d": {"count": 0, "macs": 0, "flops": 0},
    }
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _register_hook(name: str, module: nn.Module) -> None:
        def _hook(mod: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            in_tensor = inputs[0]
            in_shape = tuple(int(d) for d in in_tensor.shape)
            out_shape = tuple(int(d) for d in output.shape)

            if isinstance(mod, nn.Conv2d):
                layer_type = "Conv2d"
                batch_size, c_out, h_out, w_out = out_shape
                out_elems = batch_size * c_out * h_out * w_out
                k_h, k_w = mod.kernel_size
                macs = out_elems * (mod.in_channels // mod.groups) * k_h * k_w
                flops = 2 * macs + (out_elems if mod.bias is not None else 0)
            elif isinstance(mod, nn.Linear):
                layer_type = "Linear"
                out_elems = output.numel()
                batch_elems = out_elems // mod.out_features
                macs = batch_elems * mod.in_features * mod.out_features
                flops = 2 * macs + (out_elems if mod.bias is not None else 0)
            elif isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
                layer_type = "BatchNorm2d" if isinstance(mod, nn.BatchNorm2d) else "BatchNorm1d"
                numel = output.numel()
                macs = numel * (2 if mod.affine else 1)
                flops = 2 * macs
            else:
                return

            by_layer_type[layer_type]["count"] += 1
            by_layer_type[layer_type]["macs"] += int(macs)
            by_layer_type[layer_type]["flops"] += int(flops)
            layer_records.append(
                {
                    "name": name,
                    "type": layer_type,
                    "input_shape": in_shape,
                    "output_shape": out_shape,
                    "macs": int(macs),
                    "flops": int(flops),
                }
            )

        hooks.append(module.register_forward_hook(_hook))

    for mod_name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.BatchNorm1d)):
            _register_hook(mod_name, mod)

    was_training = model.training
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    try:
        model.eval()
        dummy = torch.zeros(input_shape, device=device)
        with torch.no_grad():
            _ = model(dummy)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    conv_linear_macs = by_layer_type["Conv2d"]["macs"] + by_layer_type["Linear"]["macs"]
    conv_linear_flops = by_layer_type["Conv2d"]["flops"] + by_layer_type["Linear"]["flops"]
    bn_macs = by_layer_type["BatchNorm2d"]["macs"] + by_layer_type["BatchNorm1d"]["macs"]
    bn_flops = by_layer_type["BatchNorm2d"]["flops"] + by_layer_type["BatchNorm1d"]["flops"]

    return {
        "input_shape": tuple(input_shape),
        "macs": conv_linear_macs + bn_macs,
        "flops": conv_linear_flops + bn_flops,
        "conv_linear_macs": conv_linear_macs,
        "conv_linear_flops": conv_linear_flops,
        "bn_macs": bn_macs,
        "bn_flops": bn_flops,
        "by_layer_type": by_layer_type,
        "layers": layer_records,
    }


def get_model_profile(
    name: str,
    num_classes: int = 10,
    input_shape: tuple[int, int, int, int] = (1, 3, 32, 32),
) -> dict[str, Any]:
    """Build model and return deterministic parameters, size, MACs, and FLOPs."""
    model = build_model(name, num_classes=num_classes)
    complexity = compute_flops_macs(model, input_shape=input_shape)
    return {
        "model": name,
        "parameters": count_parameters(model),
        "trainable_parameters": count_parameters(model, trainable_only=True),
        "size_mb": model_size_mb(model),
        **complexity,
    }


if __name__ == "__main__":
    for model_name in MODEL_NAMES:
        prof = get_model_profile(model_name)
        print(
            f"{model_name:10s} | params={prof['parameters']:,} | "
            f"size={prof['size_mb']:.4f} MiB | "
            f"conv+lin MACs={prof['conv_linear_macs']:,} | "
            f"total MACs={prof['macs']:,} | total FLOPs={prof['flops']:,}"
        )
