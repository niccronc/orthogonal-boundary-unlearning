import os
import sys
import torch
import torch.nn as nn
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.projector import CovarianceAccumulator
from src.models.activation_collector import build_null_space_projectors
from src.models.unlearn_trainer import train_unlearning

def test_build_null_space_projectors():
    hidden_dim = 32
    target_layers = [
        ("layer1.o_proj", nn.Linear(hidden_dim, hidden_dim)),
        ("layer2.o_proj", nn.Linear(hidden_dim, hidden_dim))
    ]
    
    k_accs = {}
    for name, module in target_layers:
        acc = CovarianceAccumulator(hidden_dim, torch.device("cpu"))
        # Add low-rank activations
        h = torch.randn(10, 4, hidden_dim)
        acc.update(h)
        k_accs[name] = acc
        
    projectors = build_null_space_projectors(k_accs, target_layers, tau=0.95, dtype=torch.float32)
    
    assert len(projectors) == 2
    for name, P in projectors.items():
        assert P.shape == (hidden_dim, hidden_dim)
        # Symmetry: P = P^T
        diff_sym = torch.max(torch.abs(P - P.T)).item()
        assert diff_sym < 1e-5, f"Projector {name} not symmetric"
        # Idempotency: P @ P = P
        diff_idem = torch.max(torch.abs(P @ P - P)).item()
        assert diff_idem < 1e-5, f"Projector {name} not idempotent"

def test_train_unlearning_smoke(monkeypatch):
    class DummyTokenizer:
        pad_token = 0
        eos_token = 1
        pad_token_id = 0
        eos_token_id = 1
        def __call__(self, text, **kwargs):
            return {
                "input_ids": torch.randint(0, 100, (2, 8)),
                "attention_mask": torch.ones((2, 8), dtype=torch.long)
            }

    hidden_size = 16
    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(hidden_size, hidden_size)
            self.o_proj = nn.Linear(hidden_size, hidden_size)
        def forward(self, input_ids, labels=None, **kwargs):
            x = torch.randn(input_ids.shape[0], input_ids.shape[1], hidden_size)
            x = self.linear(x)
            out = self.o_proj(x)
            loss = out.sum()
            class Out:
                pass
            res = Out()
            res.loss = loss
            return res

    # Mock dataloader to return dummy strings
    def mock_get_dataloader(*args, **kwargs):
        return [["harmful instruction A", "harmful instruction B"]]

    monkeypatch.setattr("src.models.unlearn_trainer.get_dataloader", mock_get_dataloader)

    model = TinyLM()
    tokenizer = DummyTokenizer()
    p_perp = {"o_proj": torch.eye(hidden_size)}

    unlearned_model = train_unlearning(
        model=model,
        tokenizer=tokenizer,
        device="cpu",
        p_perp_dict=p_perp,
        epochs=1,
        batch_size=2,
        max_steps=1,
        accumulation_steps=1
    )
    assert unlearned_model is not None
