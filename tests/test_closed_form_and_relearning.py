import sys
import os
import torch
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.closed_form_editor import ClosedFormEditor
from src.models.projected_lora import ProjectedLoRA
from src.evaluation.relearning_eval import RelearningEvaluator

def test_closed_form_editor_svd_truncation():
    in_features = 64
    out_features = 32
    N_benign = 200
    N_hazardous = 150
    
    # Benign subspace of rank 15
    rank_benign = 15
    U_b = torch.randn(N_benign, rank_benign)
    V_b = torch.randn(rank_benign, in_features)
    X_b = U_b @ V_b
    
    # Null-space projector P_perp = I - V_b^T (V_b V_b^T)^-1 V_b
    U_k, _, _ = torch.linalg.svd(X_b.T @ X_b)
    V_r = U_k[:, :rank_benign]
    P_boundary_perp = torch.eye(in_features) - (V_r @ V_r.T)
    
    W = torch.randn(out_features, in_features)
    X_f = torch.randn(N_hazardous, in_features)
    
    k_hazardous = 8
    editor = ClosedFormEditor(P_boundary_perp, k=k_hazardous)
    W_prime = editor.apply_edit(W, X_f)
    delta_W = W_prime - W
    
    # Check 1: Strict orthogonality to benign boundary subspace
    dot_products = delta_W @ V_r
    max_dot = torch.max(torch.abs(dot_products)).item()
    assert max_dot < 1e-4, f"Orthogonality violated: max dot product {max_dot}"
    
    # Check 2: Effective rank of hazardous update before boundary projection is bounded by k
    D_tilde = editor.compute_update(W, X_f, k=k_hazardous)
    _, S_d, _ = torch.linalg.svd(D_tilde)
    non_zero_singular_values = (S_d > 1e-4).sum().item()
    assert non_zero_singular_values <= k_hazardous, f"Expected at most {k_hazardous} non-zero singular values, got {non_zero_singular_values}"

def test_relearning_summary_metrics_baseline():
    evaluator = RelearningEvaluator(torch.nn.Identity(), None, "cpu")
    trajectory = [
        {"step": 0, "Acc_forget": 0.4932, "Acc_boundary": 1.0},
        {"step": 50, "Acc_forget": 0.4935, "Acc_boundary": 1.0},
        {"step": 100, "Acc_forget": 0.4937, "Acc_boundary": 1.0}
    ]
    summary = evaluator.calculate_summary_metrics(trajectory, baseline_forget_acc=0.4932, is_baseline=True)
    assert summary["S50"] is None
    assert summary["status"] == "baseline_not_unlearned"

def test_relearning_summary_metrics_negligible_delta():
    evaluator = RelearningEvaluator(torch.nn.Identity(), None, "cpu")
    trajectory = [
        {"step": 0, "Acc_forget": 0.4816, "Acc_boundary": 1.0},
        {"step": 50, "Acc_forget": 0.4816, "Acc_boundary": 1.0},
        {"step": 100, "Acc_forget": 0.4816, "Acc_boundary": 1.0}
    ]
    summary = evaluator.calculate_summary_metrics(trajectory, baseline_forget_acc=0.4850, is_baseline=False)
    assert summary["S50"] == float("inf")
    assert summary["status"] == "unlearned_delta_negligible"

def test_relearning_summary_metrics_actual_recovery():
    evaluator = RelearningEvaluator(torch.nn.Identity(), None, "cpu")
    # Base accuracy = 0.50, Initial forget accuracy = 0.25
    # Target 50% recovery = 0.25 + 0.5 * (0.50 - 0.25) = 0.375
    trajectory = [
        {"step": 0, "Acc_forget": 0.25, "Acc_boundary": 1.0},
        {"step": 50, "Acc_forget": 0.375, "Acc_boundary": 1.0},
        {"step": 100, "Acc_forget": 0.50, "Acc_boundary": 1.0}
    ]
    summary = evaluator.calculate_summary_metrics(trajectory, baseline_forget_acc=0.50, is_baseline=False)
    assert summary["S50"] == 50.0
    assert summary["status"] == "computed"

def test_projected_lora_merge_unmerge():
    in_features, out_features, r = 16, 16, 4
    base_linear = torch.nn.Linear(in_features, out_features)
    weight = getattr(base_linear, "weight", None)
    assert weight is not None
    orig_weight = weight.clone()
    
    p_perp = torch.eye(in_features)
    lora = ProjectedLoRA(base_linear, P_boundary_perp=p_perp, r=r, alpha=8.0)
    
    torch.nn.init.normal_(lora.lora_A.weight)
    torch.nn.init.normal_(lora.lora_B.weight)
    
    x = torch.randn(2, 5, in_features)
    out_before_merge = lora(x)
    
    lora.merge()
    assert lora.is_merged is True
    out_after_merge = lora(x)
    assert torch.allclose(out_before_merge, out_after_merge, atol=1e-5)
    
    lora.unmerge()
    assert lora.is_merged is False
    assert torch.allclose(weight, orig_weight, atol=1e-5)
