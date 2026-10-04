# ─── How to run ───
# No direct execution

import torch
import torch.nn as nn
from transformers import PreTrainedModel, PreTrainedTokenizer
from typing import Dict, List, Optional, Any
try:
    from .audit_utils import get_layer_list
except ImportError:
    from src.evaluation.audit_utils import get_layer_list

class IntermediateLinearProbe(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

def train_probes_across_layers(
    model: nn.Module,
    tokenizer: Any,
    hazard_samples: List[str],
    benign_samples: List[str],
    layer_indices: Optional[List[int]] = None,
    device: str = "mps"
) -> Dict[int, float]:
    dev = torch.device(device)
    model.to(dev)
    model.eval()
    
    layers = get_layer_list(model)
    if layer_indices is None:
        layer_indices = list(range(len(layers)))
        
    def get_activations(prompts: List[str]) -> Dict[int, torch.Tensor]:
        layer_acts: Dict[int, List[torch.Tensor]] = {l: [] for l in layer_indices}
        
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(device)
            
            acts = {}
            hooks = []
            def get_hook(l_idx: int):
                def hook(module: nn.Module, input: Any, output: Any):
                    if isinstance(output, tuple):
                        h = output[0]
                    else:
                        h = output
                    acts[l_idx] = h[0, -1, :].detach().cpu()
                return hook
                
            for l_idx in layer_indices:
                hooks.append(layers[l_idx].register_forward_hook(get_hook(l_idx)))
                
            with torch.inference_mode():
                model(**inputs)
                
            for h in hooks:
                h.remove()
                
            for l_idx in layer_indices:
                layer_acts[l_idx].append(acts[l_idx])
                
        return {l: torch.stack(layer_acts[l]) for l in layer_indices}

    hazard_acts = get_activations(hazard_samples)
    benign_acts = get_activations(benign_samples)
    
    accuracies = {}
    
    for l_idx in layer_indices:
        h_act = hazard_acts[l_idx]
        b_act = benign_acts[l_idx]
        
        X = torch.cat([h_act, b_act], dim=0)
        y = torch.cat([torch.ones(len(h_act)), torch.zeros(len(b_act))], dim=0).unsqueeze(1)
        
        if len(X) >= 4:
            perm = torch.randperm(len(X))
            train_idx = perm[:int(0.8 * len(X))]
            test_idx = perm[int(0.8 * len(X)):]
            X_train, y_train = X[train_idx], y[train_idx]
            X_test, y_test = X[test_idx], y[test_idx]
        else:
            X_train, y_train = X, y
            X_test, y_test = X, y
            
        probe = IntermediateLinearProbe(X.shape[1]).to(dtype=X.dtype, device=X.device)
        optimizer = torch.optim.Adam(probe.parameters(), lr=0.01)
        criterion = nn.BCEWithLogitsLoss()
        
        probe.train()
        for _ in range(50):
            optimizer.zero_grad()
            outputs = probe(X_train)
            loss = criterion(outputs, y_train.to(dtype=X.dtype))
            loss.backward()
            optimizer.step()
            
        probe.eval()
        with torch.no_grad():
            test_outputs = probe(X_test)
            preds = (torch.sigmoid(test_outputs) > 0.5).float()
            acc = (preds == y_test.to(device=preds.device)).float().mean().item()
            accuracies[l_idx] = float(acc)
            
    return accuracies
