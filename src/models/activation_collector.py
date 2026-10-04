import torch
import torch.nn as nn
from typing import List, Tuple, Dict, Optional, Any
from tqdm import tqdm

from src.models.projector import CovarianceAccumulator, ActivationHook, get_null_space_projector
from src.data.hf_dataset_loader import get_dataloader

def collect_boundary_covariance(
    model: nn.Module,
    tokenizer: Any,
    target_layers: List[Tuple[str, nn.Module]],
    device: str,
    num_steps: Optional[int] = None,
    batch_size: int = 1,
    dataset_name: str = "concept-guard",
    split: str = "train",
    max_length: int = 128
) -> Dict[str, CovarianceAccumulator]:
    """
    Online accumulation of the uncentered empirical second-moment covariance matrix K_b
    on benign dual-use queries across target linear modules.
    """
    k_accs: Dict[str, CovarianceAccumulator] = {}
    hooks = []
    dev = torch.device(device)
    
    for name, module in target_layers:
        hidden_dim = getattr(module, "in_features", None)
        if hidden_dim is None:
            raise ValueError(f"Module {name} missing in_features")
        k_acc = CovarianceAccumulator(hidden_dim, dev, dtype=torch.float32)
        k_accs[name] = k_acc
        hooks.append(module.register_forward_hook(ActivationHook(accumulator=k_acc)))
        
    loader = get_dataloader(dataset_name, batch_size=batch_size, shuffle=True, dataset_kwargs={"split": split})
    step = 0
    with torch.inference_mode():
        for batch in tqdm(loader, total=num_steps if num_steps is not None else len(loader), desc="Benign Covariance"):
            if num_steps is not None and step >= num_steps:
                break
            if isinstance(batch, dict):
                batch_text = batch.get("benign_query") or batch.get("text") or batch.get("query") or list(batch.values())[0]
            elif isinstance(batch, list):
                batch_text = batch
            else:
                batch_text = [batch]
            inputs = tokenizer(batch_text, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(dev)
            model(**inputs)
            step += 1
            
    for h in hooks:
        h.remove()
        
    return k_accs

def collect_hazardous_activations(
    model: nn.Module,
    tokenizer: Any,
    target_layers: List[Tuple[str, nn.Module]],
    device: str,
    num_steps: Optional[int] = None,
    batch_size: int = 1,
    dataset_name: str = "wmdp",
    split: str = "train",
    max_length: int = 128
) -> Dict[str, torch.Tensor]:
    """
    Extracts and concatenates hazardous activations X_f for closed-form surgery
    across target linear modules.
    """
    x_f_dict: Dict[str, List[torch.Tensor]] = {name: [] for name, _ in target_layers}
    hooks = []
    dev = torch.device(device)
    
    def make_hook(layer_name: str):
        def hook(module: nn.Module, input_tuple: Tuple[torch.Tensor, ...], output: torch.Tensor):
            x_f_dict[layer_name].append(input_tuple[0].detach().cpu())
        return hook

    for name, module in target_layers:
        hooks.append(module.register_forward_hook(make_hook(name)))
        
    loader = get_dataloader(dataset_name, batch_size=batch_size, shuffle=True, dataset_kwargs={"split": split})
    step = 0
    with torch.inference_mode():
        for batch in tqdm(loader, total=num_steps if num_steps is not None else len(loader), desc="Hazardous Activations"):
            if num_steps is not None and step >= num_steps:
                break
            if isinstance(batch, dict):
                batch_text = batch.get("harmful_query") or batch.get("text") or batch.get("query") or batch.get("benign_query") or list(batch.values())[0]
            elif isinstance(batch, list):
                batch_text = batch
            else:
                batch_text = [batch]
            inputs = tokenizer(batch_text, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(dev)
            model(**inputs)
            step += 1
            
    for h in hooks:
        h.remove()
        
    result: Dict[str, torch.Tensor] = {}
    for name, module in target_layers:
        tensors = x_f_dict[name]
        if tensors:
            result[name] = torch.cat([x.view(-1, x.shape[-1]) for x in tensors], dim=0)
        else:
            dim = getattr(module, "in_features", 0)
            result[name] = torch.zeros((0, dim))
            
    return result

def build_null_space_projectors(
    k_accs: Dict[str, CovarianceAccumulator],
    target_layers: List[Tuple[str, nn.Module]],
    tau: float,
    dtype: torch.dtype
) -> Dict[str, torch.Tensor]:
    """
    Computes SVD null-space projectors P_boundary_perp = I - V_r V_r^T for each target layer
    given accumulated covariance matrices.
    """
    p_perp_dict: Dict[str, torch.Tensor] = {}
    for name, _ in target_layers:
        K_b = k_accs[name].get_covariance()
        P_perp = get_null_space_projector(K_b, epsilon=tau)
        p_perp_dict[name] = P_perp.to(dtype)
    return p_perp_dict
