import torch
import torch.nn as nn
from typing import List, Optional

class CovarianceAccumulator:
    """
    Accumulates the uncentered second-moment matrix K = 1/M * sum(h h^T) online.
    For large datasets (large M), use dtype=torch.float64 to avoid precision loss or overflow.
    """
    def __init__(self, hidden_dim: int, device: torch.device, dtype: torch.dtype = torch.float32):
        self.hidden_dim = hidden_dim
        self.device = device
        self.dtype = dtype
        self.K_sum = torch.zeros((hidden_dim, hidden_dim), device=device, dtype=dtype)
        self.num_samples = 0

    def update(self, activations: torch.Tensor):
        """
        Updates the accumulation with a new batch of activations.
        activations: [batch_size, seq_len, hidden_dim] or [num_samples, hidden_dim]
        
        Note: Accumulates in self.dtype. Use float64 for high-precision large-scale sums.
        """
        if activations.ndim == 3:
            activations = activations.view(-1, activations.size(-1))
        
        # Accumulate in higher precision to avoid overflow/precision loss
        self.K_sum += activations.T.to(self.dtype) @ activations.to(self.dtype)
        self.num_samples += activations.size(0)

    def get_covariance(self) -> torch.Tensor:
        """
        Returns the final covariance matrix K.
        """
        if self.num_samples == 0:
            raise ValueError("No activations accumulated")
        return self.K_sum / self.num_samples

class ActivationHook:
    """
    Forward hook to capture input activations to a layer.
    Supports optional online accumulation via CovarianceAccumulator.
    """
    def __init__(self, accumulator: Optional[CovarianceAccumulator] = None):
        self.activations: Optional[torch.Tensor] = None
        self.accumulator = accumulator

    def __call__(self, module: nn.Module, input: tuple[torch.Tensor, ...], output: torch.Tensor):
        # input is a tuple of (hidden_states, ...)
        # We want the hidden states which is usually the first element
        h = input[0].detach()
        if self.accumulator is not None:
            self.accumulator.update(h)
        else:
            self.activations = h

class FisherAccumulator:
    """
    Accumulates the Fisher Information Matrix F = 1/M * sum(grad_h grad_h^T) online.
    For large datasets (large M), use dtype=torch.float64 to avoid precision loss or overflow.
    """
    def __init__(self, hidden_dim: int, device: torch.device, dtype: torch.dtype = torch.float32):
        self.hidden_dim = hidden_dim
        self.device = device
        self.dtype = dtype
        self.F_sum = torch.zeros((hidden_dim, hidden_dim), device=device, dtype=dtype)
        self.num_samples = 0

    def update(self, grads: torch.Tensor):
        """
        Updates the accumulation with a new batch of gradients.
        grads: [batch_size, seq_len, hidden_dim] or [num_samples, hidden_dim]
        
        Note: Accumulates in self.dtype. Use float64 for high-precision large-scale sums.
        """
        if grads.ndim == 3:
            grads = grads.view(-1, grads.size(-1))
        
        # Accumulate in higher precision to avoid overflow/precision loss
        self.F_sum += grads.T.to(self.dtype) @ grads.to(self.dtype)
        self.num_samples += grads.size(0)

    def get_fisher(self) -> torch.Tensor:
        """
        Returns the final Fisher Information Matrix F.
        """
        if self.num_samples == 0:
            raise ValueError("No gradients accumulated")
        return self.F_sum / self.num_samples

class GradientHook:
    """
    Backward hook to capture gradients of hidden states.
    Supports optional online accumulation via FisherAccumulator.
    """
    def __init__(self, accumulator: Optional[FisherAccumulator] = None):
        self.grads: Optional[torch.Tensor] = None
        self.accumulator = accumulator

    def __call__(self, module: nn.Module, grad_input: tuple[torch.Tensor, ...], grad_output: tuple[torch.Tensor, ...]):
        # grad_output is a tuple of (grad_hidden_states, ...)
        # We want the gradient with respect to the output of the layer
        g = grad_output[0].detach()
        if self.accumulator is not None:
            self.accumulator.update(g)
        else:
            self.grads = g

def compute_covariance(activations: torch.Tensor) -> torch.Tensor:
    """
    Computes the uncentered second-moment (covariance) matrix K = 1/M * sum(h h^T).
    Note: For large datasets, use CovarianceAccumulator to avoid OOM.
    """
    if activations.ndim == 3:
        activations = activations.view(-1, activations.size(-1))
    
    M = activations.size(0)
    # Use float32 for the matrix multiplication to ensure stability
    K = (activations.T.float() @ activations.float()) / M
    return K

def calculate_rank(singular_values: torch.Tensor, epsilon: float, hidden_dim: int) -> int:
    """
    Determines the rank r based on variance threshold epsilon.
    """
    cumulative_variance = torch.cumsum(singular_values, dim=0) / torch.sum(singular_values)
    r = int(torch.searchsorted(cumulative_variance, epsilon).item()) + 1
    return max(1, min(r, hidden_dim))

def get_null_space_projector(K: torch.Tensor, r: Optional[int] = None, epsilon: float = 0.99) -> torch.Tensor:
    """
    Performs Truncated SVD on K and returns the null-space projection matrix P_perp = I - V_r V_r^T.
    r: Number of singular vectors to keep. If None, use epsilon to determine r.
    epsilon: Variance threshold to explain.
    """
    # Cast to float32 for SVD as it might not be supported for bfloat16 on CPU/MPS
    original_dtype = K.dtype
    K_f32 = K.to(torch.float32)
    
    U, S, Vh = torch.linalg.svd(K_f32)
    
    if r is None:
        r = calculate_rank(S, epsilon, K.size(0))

    # V_r is the first r columns of U (since K is symmetric, U = V)
    V_r = U[:, :r]
    
    # P_perp = I - V_r V_r^T
    I = torch.eye(K.size(0), device=K.device, dtype=torch.float32)
    P_perp = I - (V_r @ V_r.T)
    
    return P_perp.to(original_dtype)
