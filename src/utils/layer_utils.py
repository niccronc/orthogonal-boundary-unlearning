import logging
from typing import List, Tuple, Optional, Any
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

def get_transformer_layers(model: nn.Module) -> Any:
    """
    Discovers and returns the sequential transformer block layers across
    common architectures (LLaMA, Gemma, Qwen, SmolLM, Granite, Mistral, etc.).
    """
    lm = None
    for attr in ["model", "transformer", "language_model"]:
        if hasattr(model, attr):
            lm = getattr(model, attr)
            break
    if lm is None:
        lm = model

    layers = None
    for attr in ["layers", "h", "blocks", "language_model.layers"]:
        if "." in attr:
            parts = attr.split(".")
            curr = lm
            for p in parts:
                if hasattr(curr, p):
                    curr = getattr(curr, p)
                else:
                    curr = None
                    break
            if curr is not None:
                layers = curr
                break
        elif hasattr(lm, attr):
            layers = getattr(lm, attr)
            break

    if layers is None:
        for name, module in lm.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) > 5:
                layers = module
                break

    if layers is None:
        raise ValueError(f"Could not find transformer layers in model structure: {type(model)}")

    return layers

def get_mlp_layers(model: nn.Module, layer_indices: List[int]) -> List[nn.Module]:
    """
    Extracts MLP submodules from the model for the specified layer indices.
    """
    layers = get_transformer_layers(model)
    target_layers = []

    for idx in layer_indices:
        layer = layers[idx]
        found = False
        for name, module in layer.named_modules():
            if any(p in name.lower() for p in ["mlp", "feed_forward", "ffn"]):
                if "." not in name or name.count(".") == 0:
                    target_layers.append(module)
                    found = True
                    break

        if not found:
            for name, module in layer.named_modules():
                if "mlp" in name.lower() or "feed_forward" in name.lower():
                    target_layers.append(module)
                    found = True
                    break

        if not found:
            raise ValueError(f"Could not find MLP module in layer {idx}")

    return target_layers

def get_target_modules(model: nn.Module) -> Tuple[List[Optional[nn.Module]], List[Optional[nn.Module]]]:
    """
    Extracts attention output (o_proj) and MLP down projection (down_proj) layers
    across all transformer layers of the model.
    """
    layers = get_transformer_layers(model)
    o_projs = []
    down_projs = []

    for layer in layers:
        o_proj = None
        down_proj = None

        for name, module in layer.named_modules():
            if "o_proj" in name.lower() or "out_proj" in name.lower():
                if hasattr(module, "weight") and hasattr(module, "in_features"):
                    o_proj = module
            if "down_proj" in name.lower():
                if hasattr(module, "weight") and hasattr(module, "in_features"):
                    down_proj = module

        if o_proj is None:
            for name, module in layer.named_modules():
                if ("attn" in name.lower() or "attention" in name.lower()) and hasattr(module, "weight") and hasattr(module, "in_features") and "out" in name.lower():
                    o_proj = module
                    break

        if down_proj is None:
            for name, module in layer.named_modules():
                if ("mlp" in name.lower() or "ffn" in name.lower()) and hasattr(module, "weight") and hasattr(module, "in_features") and "down" in name.lower():
                    down_proj = module
                    break

        o_projs.append(o_proj)
        down_projs.append(down_proj)

    return o_projs, down_projs

def get_target_layers(model: nn.Module, fraction: float = 0.25) -> List[Tuple[str, nn.Module]]:
    """
    Finds attention output projection layers located in the last `fraction` (default 25%) of the model.
    Supports diverse architectures (LLaMA/Qwen/Gemma o_proj, GPT-NeoX/Falcon out_proj, GPT-2 c_proj).
    """
    target_suffixes = ["o_proj", "out_proj", "c_proj"]
    proj_layers: List[Tuple[str, nn.Module]] = []
    
    for suffix in target_suffixes:
        matched: List[Tuple[str, nn.Module]] = []
        for name, module in model.named_modules():
            if name.endswith(suffix) and hasattr(module, "weight") and hasattr(module, "in_features"):
                matched.append((name, module))
        if matched:
            proj_layers = matched
            break

    if not proj_layers:
        raise ValueError(f"Could not automatically detect attention output projection layers in {type(model)}.")

    num_layers = len(proj_layers)
    start_idx = int(num_layers * (1.0 - fraction))
    return proj_layers[start_idx:]

def compute_subspace_similarity(U_K: torch.Tensor, U_F: torch.Tensor, r_K: int, r_F: int) -> float:
    """
    Computes principal angle cosine similarity between the dominant subspaces of K and F.
    """
    if r_K == 0 or r_F == 0:
        return 0.0

    V_K = U_K[:, :r_K].to(torch.float32)
    V_F = U_F[:, :r_F].to(torch.float32)

    M = torch.matmul(V_K.T, V_F)
    try:
        S = torch.linalg.svdvals(M)
        return torch.mean(S).item()
    except Exception as e:
        logger.error(f"Error computing subspace similarity: {e}")
        return 0.0
