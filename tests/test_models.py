"""Tests for model architectures, parameter counts, FLOPs/MACs, and gradient flow."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.models import MODEL_NAMES, build_model, count_parameters, get_model_profile

EXPECTED_SPECS = {
    "MLP": {"params": 1708810, "macs": 1708032, "flops": 3416842},
    "SmallCNN": {"params": 20138, "macs": 5702272, "flops": 11404554},
    "MediumCNN": {"params": 1148874, "macs": 153225728, "flops": 306451466},
    "DeepCNN": {"params": 2797610, "macs": 139913728, "flops": 279827466},
}


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_model_output_shape_params_and_complexity(model_name: str) -> None:
    expected = EXPECTED_SPECS[model_name]
    model = build_model(model_name, num_classes=10)
    profile = get_model_profile(model_name, num_classes=10, input_shape=(1, 3, 32, 32))

    assert count_parameters(model) == expected["params"]
    assert profile["parameters"] == expected["params"]
    assert profile["trainable_parameters"] == expected["params"]
    assert profile["macs"] == expected["macs"]
    assert profile["flops"] == expected["flops"]

    x = torch.randn(4, 3, 32, 32)
    model.eval()
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 10)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_model_backward_gradient_flow(model_name: str) -> None:
    torch.manual_seed(42)
    model = build_model(model_name, num_classes=10)
    model.train()

    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))
    criterion = nn.CrossEntropyLoss()

    out = model(x)
    loss = criterion(out, y)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(grads) > 0
    for g in grads:
        assert g is not None
        assert torch.isfinite(g).all()
        assert g.abs().sum().item() > 0.0
