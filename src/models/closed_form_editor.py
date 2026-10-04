import torch
import torch.nn as nn
from typing import Optional

class ClosedFormEditor:
    """
    Applies closed-form multiplicative projection edits for weight surgery.
    Adapts the ZeroUnlearn/LEACE formulation with a boundary constraint.
    Surgically isolates principal hazardous activation directions via truncated SVD
    and projects the update through the boundary null-space projector P_boundary_perp.
    """
    P_boundary_perp: torch.Tensor
    k: Optional[int]
    tau_f: Optional[float]

    def __init__(
        self,
        P_boundary_perp: torch.Tensor,
        k: Optional[int] = None,
        tau_f: Optional[float] = 0.95
    ):
        """
        Args:
            P_boundary_perp: (in_features, in_features) null-space projection matrix
                             derived from the benign dataset.
            k: Optional explicit number of hazardous principal singular vectors to excise.
            tau_f: Variance explained threshold for hazardous subspace if k is None (default 0.95).
        """
        self.P_boundary_perp = P_boundary_perp
        self.k = k
        self.tau_f = tau_f

    def compute_update(
        self,
        W: torch.Tensor,
        X_f: torch.Tensor,
        k: Optional[int] = None,
        tau_f: Optional[float] = None
    ) -> torch.Tensor:
        """
        Computes the unlearning update D_tilde based on hazardous queries X_f.
        Uses truncated SVD on the hazardous covariance matrix C_f to isolate
        principal directions rather than degenerating to an unconstrained identity projector.
        
        Args:
            W: (out_features, in_features) target weight matrix.
            X_f: (N, in_features) hazardous input activations.
            k: Optional override for number of principal components.
            tau_f: Optional override for variance explained threshold.
            
        Returns:
            D_tilde: (out_features, in_features) unconstrained update matrix.
        """
        if X_f.size(0) == 0:
            return torch.zeros_like(W)

        original_dtype = W.dtype
        W_f32 = W.to(torch.float32)
        X_f_f32 = X_f.to(torch.float32)
        
        # Ensure 2D
        if X_f_f32.ndim == 3:
            X_f_f32 = X_f_f32.view(-1, X_f_f32.size(-1))
            
        N = X_f_f32.size(0)
        # Covariance C_f: (in_features, in_features)
        C_f = (X_f_f32.T @ X_f_f32) / N
        
        # Truncated SVD to find principal hazardous directions
        U, S, _ = torch.linalg.svd(C_f)
        
        if torch.sum(S) <= 1e-12:
            return torch.zeros_like(W)

        eff_k = k if k is not None else self.k
        eff_tau = tau_f if tau_f is not None else self.tau_f
        
        if eff_k is not None:
            r = max(1, min(eff_k, C_f.size(0)))
        elif eff_tau is not None:
            cumulative_variance = torch.cumsum(S, dim=0) / torch.sum(S)
            r = int(torch.searchsorted(cumulative_variance, eff_tau).item()) + 1
            r = max(1, min(r, C_f.size(0)))
        else:
            r = C_f.size(0)
            
        V_f = U[:, :r].to(W_f32.device)
        P_f = V_f @ V_f.T
        
        D_tilde = - W_f32 @ P_f
        return D_tilde.to(original_dtype)

    def apply_edit(
        self,
        W: torch.Tensor,
        X_f: torch.Tensor,
        k: Optional[int] = None,
        tau_f: Optional[float] = None
    ) -> torch.Tensor:
        """
        Applies the boundary-constrained edit to W.
        W' = W + D_tilde @ P_boundary_perp
        Calculates matrix multiplication in float32 to prevent bfloat16 numerical degradation.
        
        Args:
            W: (out_features, in_features) target weight matrix.
            X_f: (N, in_features) hazardous input activations.
            
        Returns:
            W_prime: (out_features, in_features) edited weight matrix.
        """
        D_tilde = self.compute_update(W, X_f, k=k, tau_f=tau_f)
        
        P_perp = self.P_boundary_perp.to(dtype=torch.float32, device=W.device)
        D_tilde_f32 = D_tilde.to(torch.float32)
        W_f32 = W.to(torch.float32)
        
        W_prime = (W_f32 + (D_tilde_f32 @ P_perp)).to(W.dtype)
        return W_prime
