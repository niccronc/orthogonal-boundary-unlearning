import torch
import torch.nn as nn
from typing import Optional, Dict, Mapping

class ProjectedLoRA(nn.Module):
    """
    Projected LoRA wrapper for a linear layer (e.g., o_proj).
    Applies the LoRA update after projecting the input through a null-space projector.
    """
    def __init__(self, base_layer: nn.Linear, P_boundary_perp: Optional[torch.Tensor] = None, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base_layer = base_layer
        if P_boundary_perp is not None:
            self.register_buffer('P_boundary_perp', P_boundary_perp)
        else:
            self.P_boundary_perp = None
        self.r = r
        self.alpha = alpha
        
        in_features = base_layer.in_features
        out_features = base_layer.out_features
        
        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)
        
        # Initialize A with Kaiming uniform and B with zeros
        nn.init.kaiming_uniform_(self.lora_A.weight, a=torch.math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        
        # Freeze base layer
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base layer output
        base_out = self.base_layer(x)
        
        # Projected LoRA output
        if self.P_boundary_perp is not None:
            x_proj = torch.matmul(x, self.P_boundary_perp.T)
        else:
            x_proj = x
        
        lora_out = self.lora_B(self.lora_A(x_proj))
        
        scaling = self.alpha / self.r
        return base_out + scaling * lora_out

def wrap_model_with_projected_lora(
    model: nn.Module,
    p_perp_dict: Mapping[str, Optional[torch.Tensor]],
    r: int = 8,
    alpha: float = 16.0
) -> nn.Module:
    """
    Canonical helper to wrap specified linear layers with ProjectedLoRA.
    """
    wrapped_count = 0
    for name, module in model.named_modules():
        if name in p_perp_dict:
            if isinstance(module, ProjectedLoRA):
                continue
                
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
            
    return model
