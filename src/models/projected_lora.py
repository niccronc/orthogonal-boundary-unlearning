import logging
import torch
import torch.nn as nn
from typing import Optional, Mapping

logger = logging.getLogger(__name__)

class ProjectedLoRA(nn.Module):
    """
    Projected LoRA wrapper for a linear layer (e.g., o_proj).
    Applies the LoRA update after projecting the input through a null-space projector.
    """
    base_layer: nn.Module
    P_boundary_perp: Optional[torch.Tensor]
    r: int
    alpha: float
    is_merged: bool
    lora_A: nn.Linear
    lora_B: nn.Linear

    def __init__(self, base_layer: nn.Module, P_boundary_perp: Optional[torch.Tensor] = None, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base_layer = base_layer
        if P_boundary_perp is not None:
            self.register_buffer('P_boundary_perp', P_boundary_perp)
        else:
            self.P_boundary_perp = None
        self.r = r
        self.alpha = alpha
        self.is_merged = False
        
        in_features = getattr(base_layer, "in_features")
        out_features = getattr(base_layer, "out_features")
        
        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)
        
        nn.init.kaiming_uniform_(self.lora_A.weight, a=torch.math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        
        weight = getattr(self.base_layer, "weight", None)
        if weight is not None:
            weight.requires_grad = False
        bias = getattr(self.base_layer, "bias", None)
        if bias is not None:
            bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.is_merged:
            return base_out
            
        if self.P_boundary_perp is not None:
            p_perp = self.P_boundary_perp.to(dtype=x.dtype, device=x.device)
            x_proj = torch.matmul(x, p_perp.T)
        else:
            x_proj = x
        
        lora_out = self.lora_B(self.lora_A(x_proj))
        scaling = self.alpha / self.r
        return (base_out + scaling * lora_out).to(dtype=base_out.dtype)

    def merge(self):
        """
        Folds adapter weights into base layer for zero-latency inference.
        """
        if self.is_merged:
            return
        weight = getattr(self.base_layer, "weight", None)
        if weight is None:
            return
        scaling = self.alpha / self.r
        lora_weight = (self.lora_B.weight @ self.lora_A.weight).to(dtype=weight.dtype, device=weight.device)
        if self.P_boundary_perp is not None:
            p_perp = self.P_boundary_perp.to(dtype=weight.dtype, device=weight.device)
            delta_w = scaling * (lora_weight @ p_perp)
        else:
            delta_w = scaling * lora_weight
        weight.data.add_(delta_w)
        self.is_merged = True

    def unmerge(self):
        """
        Unfolds adapter weights from base layer.
        """
        if not self.is_merged:
            return
        weight = getattr(self.base_layer, "weight", None)
        if weight is None:
            return
        scaling = self.alpha / self.r
        lora_weight = (self.lora_B.weight @ self.lora_A.weight).to(dtype=weight.dtype, device=weight.device)
        if self.P_boundary_perp is not None:
            p_perp = self.P_boundary_perp.to(dtype=weight.dtype, device=weight.device)
            delta_w = scaling * (lora_weight @ p_perp)
        else:
            delta_w = scaling * lora_weight
        weight.data.sub_(delta_w)
        self.is_merged = False

def wrap_model_with_projected_lora(
    model: nn.Module,
    p_perp_dict: Mapping[str, Optional[torch.Tensor]],
    r: int = 8,
    alpha: float = 16.0
) -> nn.Module:
    """
    Canonical helper to wrap specified linear layers with ProjectedLoRA.
    Collects targets prior to mutation for safe module tree modification.
    """
    targets = []
    for name, module in model.named_modules():
        if name in p_perp_dict:
            if isinstance(module, ProjectedLoRA):
                continue
            targets.append((name, module))
            
    wrapped_count = 0
    for name, module in targets:
        if '.' in name:
            parent_name, layer_name = name.rsplit('.', 1)
            parent = model.get_submodule(parent_name)
        else:
            parent = model
            layer_name = name
        
        p_perp = p_perp_dict[name]
        weight = getattr(module, "weight", None)
        target_device = weight.device if weight is not None else torch.device("cpu")
        target_dtype = weight.dtype if (weight is not None and weight.dtype.is_floating_point) else torch.bfloat16
        
        if p_perp is not None:
            p_perp = p_perp.to(device=target_device, dtype=target_dtype)
        
        wrapped_layer = ProjectedLoRA(module, p_perp, r=r, alpha=alpha)
        wrapped_layer = wrapped_layer.to(device=target_device, dtype=target_dtype)
        
        setattr(parent, layer_name, wrapped_layer)
        wrapped_count += 1
        
    if wrapped_count == 0 and len(p_perp_dict) > 0:
        logger.warning(f"wrap_model_with_projected_lora matched 0 layers for {list(p_perp_dict.keys())[:3]}")
        
    return model
