import os
import sys
import torch
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.projector import compute_covariance, get_null_space_projector, CovarianceAccumulator

def test_covariance_accumulator():
    batch_size, seq_len, hidden_dim = 2, 4, 8
    device = torch.device("cpu")
    accumulator = CovarianceAccumulator(hidden_dim, device=device)
    
    # Batch 1
    activations1 = torch.randn(batch_size, seq_len, hidden_dim)
    accumulator.update(activations1)
    
    # Batch 2
    activations2 = torch.randn(batch_size, seq_len, hidden_dim)
    accumulator.update(activations2)
    
    K = accumulator.get_covariance()
    
    # Compare with batch calculation
    all_activations = torch.cat([activations1, activations2], dim=0)
    K_expected = compute_covariance(all_activations)
    
    assert K.shape == (hidden_dim, hidden_dim)
    assert torch.allclose(K, K_expected, atol=1e-6)
    assert accumulator.num_samples == batch_size * 2 * seq_len

def test_compute_covariance():
    # Create dummy activations: [batch_size, seq_len, hidden_dim]
    batch_size, seq_len, hidden_dim = 2, 4, 8
    activations = torch.randn(batch_size, seq_len, hidden_dim)
    
    K = compute_covariance(activations)
    
    assert K.shape == (hidden_dim, hidden_dim)
    # K should be symmetric
    assert torch.allclose(K, K.T, atol=1e-6)
    # K should be positive semi-definite (all eigenvalues >= 0)
    eigenvalues = torch.linalg.eigvalsh(K)
    assert torch.all(eigenvalues >= -1e-6)

def test_get_null_space_projector():
    torch.manual_seed(42)
    hidden_dim = 8
    # Create a rank-deficient covariance matrix
    # Top 2 dimensions explain most variance
    V = torch.randn(hidden_dim, 2)
    K = V @ V.T + torch.eye(hidden_dim) * 1e-4
    
    # Threshold to keep top 2 components
    epsilon = 0.9
    P_perp = get_null_space_projector(K, epsilon=epsilon)
    
    assert P_perp.shape == (hidden_dim, hidden_dim)
    # P_perp should be a projection matrix (P^2 = P)
    assert torch.allclose(P_perp @ P_perp, P_perp, atol=1e-5)
    # P_perp should be symmetric
    assert torch.allclose(P_perp, P_perp.T, atol=1e-5)
    
    # Test that it actually projects out the top components
    # Projecting V should give near zero
    projected_V = V.T @ P_perp
    assert torch.allclose(projected_V, torch.zeros_like(projected_V), atol=1e-2)
