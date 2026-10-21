import torch
import torch.nn as nn
from torch.optim import AdamW
from typing import List, Dict, Any
from tqdm import tqdm

import gc
import logging
from typing import Mapping, Any, Optional
import torch
import torch.nn as nn
from torch.optim import AdamW

from src.models.projected_lora import wrap_model_with_projected_lora
from src.data.hf_dataset_loader import get_dataloader
from src.utils.device import clear_memory

logger = logging.getLogger(__name__)

def train_unlearning(
    model: nn.Module,
    tokenizer: Any,
    device: str,
    p_perp_dict: Optional[Mapping[str, Optional[torch.Tensor]]] = None,
    epochs: int = 1,
    batch_size: int = 1,
    lr: float = 1e-4,
    max_steps: Optional[int] = None,
    accumulation_steps: int = 8,
    max_length: int = 128
) -> nn.Module:
    """
    Canonical training loop for boundary-constrained unlearning via clamped gradient ascent.
    If p_perp_dict is provided, wraps target layers with ProjectedLoRA.
    Only optimizes LoRA parameters while keeping base weights frozen.
    """
    if p_perp_dict is not None:
        model = wrap_model_with_projected_lora(model, p_perp_dict)

    dev = torch.device(device)
    model.to(dev)

    for p in model.parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        return model

    model.train()
    optimizer = AdamW(trainable_params, lr=lr)
    dataloader = get_dataloader("wmdp", batch_size=batch_size, shuffle=True, dataset_kwargs={"split": "train"})

    optimizer.zero_grad()
    if "mps" in str(device):
        torch.mps.synchronize()
        torch.mps.empty_cache()

    step = 0
    for epoch in range(epochs):
        for batch_text in dataloader:
            if max_steps is not None and step >= max_steps:
                break

            inputs = tokenizer(batch_text, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            inputs = {k: v.to(dev) for k, v in inputs.items()}

            outputs = model(**inputs, labels=inputs["input_ids"])
            raw_loss = outputs.loss
            if raw_loss is None:
                continue

            loss = -5.0 * torch.tanh(raw_loss / 5.0)

            loss = loss / accumulation_steps
            loss.backward()
            del inputs, outputs, loss

            if (step + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            step += 1

        if max_steps is not None and step >= max_steps:
            break

    if step % accumulation_steps != 0:
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    else:
        optimizer.zero_grad(set_to_none=True)

    del optimizer
    model.eval()
    clear_memory()

    return model

if __name__ == "__main__":
    # Simple test to ensure the trainer runs
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print("Loading dummy model for testing...")
    # Use a tiny model for testing
    model_id = "sshleifer/tiny-gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(model_id, use_safetensors=True)
    
    # Create a dummy p_perp_dict for the model's hidden size
    hidden_size = model.config.n_embd
    p_perp_dict = {"o_proj": torch.eye(hidden_size)}
    
    # Let's just create a dummy model with an 'o_proj' Linear layer
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU()
            )
            self.o_proj = nn.Linear(hidden_size, hidden_size)
            
        def forward(self, input_ids, labels=None, **kwargs):
            # Dummy forward
            x = torch.randn(input_ids.shape[0], input_ids.shape[1], hidden_size, device=input_ids.device)
            x = self.layer1(x)
            x = self.o_proj(x)
            
            # Dummy loss
            loss = x.sum()
            
            class Output:
                loss: torch.Tensor = torch.tensor(0.0)
            out = Output()
            out.loss = loss
            return out
            
    dummy_model = DummyModel()
    
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    print("Starting training loop test...")
    train_unlearning(
        model=dummy_model,
        tokenizer=tokenizer,
        p_perp_dict=p_perp_dict,
        device=device,
        epochs=1,
        batch_size=2,
        max_steps=2
    )
    print("Training loop test passed.")
