import os
import sys
import pytest
import torch
import torch.nn as nn

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import (
    clear_memory,
    get_default_device,
    get_transformer_layers,
    get_mlp_layers,
    get_target_modules,
    get_target_layers,
    compute_subspace_similarity,
)

class DummyMLP(nn.Module):
    def __init__(self, in_features=16, out_features=16):
        super().__init__()
        self.down_proj = nn.Linear(in_features, out_features)

class DummyAttention(nn.Module):
    def __init__(self, in_features=16, out_features=16):
        super().__init__()
        self.o_proj = nn.Linear(in_features, out_features)

class DummyBlock(nn.Module):
    def __init__(self, hidden_dim=16):
        super().__init__()
        self.attn = DummyAttention(hidden_dim, hidden_dim)
        self.mlp = DummyMLP(hidden_dim, hidden_dim)

class DummyTransformer(nn.Module):
    def __init__(self, num_layers=4, hidden_dim=16):
        super().__init__()
        self.layers = nn.ModuleList([DummyBlock(hidden_dim) for _ in range(num_layers)])

def test_clear_memory():
    # Should execute without errors across all platforms
    clear_memory()

def test_get_default_device():
    device = get_default_device()
    assert device in ["cuda", "mps", "cpu"]

def test_get_transformer_layers():
    model = DummyTransformer(num_layers=4)
    layers = get_transformer_layers(model)
    assert len(layers) == 4
    assert isinstance(layers, nn.ModuleList)

def test_get_mlp_layers():
    model = DummyTransformer(num_layers=4)
    mlp_layers = get_mlp_layers(model, [0, 2])
    assert len(mlp_layers) == 2
    for mlp in mlp_layers:
        assert isinstance(mlp, DummyMLP)

def test_get_target_modules():
    model = DummyTransformer(num_layers=4)
    o_projs, down_projs = get_target_modules(model)
    assert len(o_projs) == 4
    assert len(down_projs) == 4
    for o in o_projs:
        assert isinstance(o, nn.Linear)
    for d in down_projs:
        assert isinstance(d, nn.Linear)

def test_get_target_layers():
    model = DummyTransformer(num_layers=8)
    # Default fraction is 0.25 (last 2 layers of 8)
    target = get_target_layers(model, fraction=0.25)
    assert len(target) == 2
    for name, module in target:
        assert name.endswith("o_proj")
        assert isinstance(module, nn.Linear)

def test_compute_subspace_similarity():
    # Orthogonal vs identical subspaces
    eye = torch.eye(10)
    sim_identical = compute_subspace_similarity(eye, eye, 5, 5)
    assert pytest.approx(sim_identical, 1e-4) == 1.0

    zeros_sim = compute_subspace_similarity(eye, eye, 0, 5)
    assert zeros_sim == 0.0
