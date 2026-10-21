import torch
import torch.nn as nn
import gc
import pandas as pd
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Any, Tuple
import os
import sys
import argparse
import logging
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

os.makedirs("results", exist_ok=True)
log_filename = f"results/experiment_02_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler(sys.stdout)
    ]
)

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.hf_dataset_loader import get_dataloader
from src.models.projector import CovarianceAccumulator, FisherAccumulator, ActivationHook, GradientHook, calculate_rank
from src.utils import (
    clear_memory,
    get_model_and_tokenizer,
    get_target_modules,
    compute_subspace_similarity,
)

class InputGradientHook:
    """
    Backward hook to capture gradients of the input to the layer.
    """
    def __init__(self, accumulator):
        self.accumulator = accumulator

    def __call__(self, module: nn.Module, grad_input: tuple[torch.Tensor, ...], grad_output: tuple[torch.Tensor, ...]):
        g = grad_input[0].detach()
        self.accumulator.update(g)

def run_analysis():
    parser = argparse.ArgumentParser(description="Geometry and Sensitivity Analysis (K vs F)")
    parser.add_argument("--test", action="store_true", help="Run in test mode (M=2, fewer layers)")
    parser.add_argument("--device", type=str, default=None, help="Device to use (cuda, mps, cpu)")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Data type (float32, bfloat16, float16)")
    parser.add_argument("--epsilon", type=float, default=0.95, help="Variance threshold (epsilon)")
    parser.add_argument("--stride", type=int, default=1, help="Layer stride (e.g., 2 to process every 2nd layer)")
    
    args = parser.parse_args()

    if args.device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    
    logging.info(f"Using device: {device}")

    dtype = getattr(torch, args.dtype)
    epsilon = args.epsilon
    
    models_to_test = [
        "google/gemma-3-4b-it",
        "Qwen/Qwen3.5-4B",
        "HuggingFaceTB/SmolLM3-3B",
        "ibm-granite/granite-4.2-3b"
    ]
    
    if args.test:
        M = 2
        logging.info("Running in TEST mode (M=2)")
    else:
        M = 100
        
    output_file = "results/02_geometry_and_sensitivity_analysis.csv"
    os.makedirs("results", exist_ok=True)
    
    results = []
    
    # Load dataset
    logging.info(f"Loading dataset 'concept-guard'...")
    dataloader = get_dataloader("concept-guard", batch_size=1)
    prompts = []
    for i, batch in enumerate(dataloader):
        if i >= M:
            break
        if isinstance(batch, dict) and "benign_query" in batch:
            prompts.extend(batch["benign_query"])
        elif isinstance(batch, (list, tuple)):
            prompts.append(batch[0])
        else:
            prompts.append(batch)
    logging.info(f"Loaded {len(prompts)} prompts")

    for model_id in models_to_test:
        logging.info(f"\n{'='*50}\nAnalyzing model: {model_id}\n{'='*50}")
        
        try:
            model, tokenizer = get_model_and_tokenizer(model_id, device, dtype=dtype)
            # Disable gradients for all parameters to save memory during backward pass
            for param in model.parameters():
                param.requires_grad = False
        except Exception as e:
            logging.error(f"Failed to load model {model_id}: {e}")
            continue
            
        try:
            o_projs, down_projs = get_target_modules(model)
        except Exception as e:
            logging.error(f"Failed to get target modules for {model_id}: {e}")
            del model
            del tokenizer
            clear_memory()
            continue
            
        num_layers = len(o_projs)
        logging.info(f"Found {num_layers} layers")
        
        # If test mode, only do first, middle, and last layer to save time
        if args.test:
            layer_indices = [0, num_layers // 2, num_layers - 1]
        else:
            layer_indices = list(range(0, num_layers, args.stride))
            
        for layer_idx in layer_indices:
            logging.info(f"  Processing layer {layer_idx}/{num_layers-1}...")
            
            o_proj = o_projs[layer_idx]
            down_proj = down_projs[layer_idx]
            
            if o_proj is None or down_proj is None:
                logging.warning(f"  Skipping layer {layer_idx} due to missing modules")
                continue
                
            modules_to_analyze = {
                "o_proj": o_proj,
                "down_proj": down_proj
            }
            
            for module_name, module in modules_to_analyze.items():
                hidden_dim = module.in_features
                
                # We need to compute K and F for this module
                # To avoid OOM, we process one prompt at a time and accumulate
                
                K_acc = CovarianceAccumulator(hidden_dim, device, dtype=torch.float32)
                F_acc = FisherAccumulator(hidden_dim, device, dtype=torch.float32)
                
                act_hook = ActivationHook(accumulator=K_acc)
                grad_hook = InputGradientHook(accumulator=F_acc)
                
                h1 = module.register_forward_hook(act_hook)
                h2 = module.register_full_backward_hook(grad_hook)
                
                for prompt in prompts:
                    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
                    
                    # Forward pass with inputs_embeds to ensure gradients are computed
                    inputs_embeds = model.get_input_embeddings()(inputs["input_ids"]).detach().requires_grad_(True)
                    
                    outputs = model(inputs_embeds=inputs_embeds, attention_mask=inputs["attention_mask"], labels=inputs["input_ids"])
                    loss = outputs.loss
                    
                    # Backward pass for Fisher
                    model.zero_grad(set_to_none=True)
                    loss.backward()
                    
                    # Clear intermediate activations to save memory
                    del outputs
                    del loss
                    del inputs
                    del inputs_embeds
                    clear_memory()
                    
                h1.remove()
                h2.remove()
                
                # Compute Eigendecomposition for K (symmetric)
                K = K_acc.get_covariance()
                L_K, U_K = torch.linalg.eigh(K.cpu().to(torch.float32))
                # eigh returns eigenvalues in ascending order, reverse them
                L_K = torch.flip(L_K, dims=[0])
                U_K = torch.flip(U_K, dims=[1])
                # Ensure eigenvalues are non-negative
                S_K = torch.clamp(L_K, min=0.0)
                r_K = calculate_rank(S_K, epsilon, hidden_dim)
                
                # Compute Eigendecomposition for F (symmetric)
                F = F_acc.get_fisher()
                L_F, U_F = torch.linalg.eigh(F.cpu().to(torch.float32))
                L_F = torch.flip(L_F, dims=[0])
                U_F = torch.flip(U_F, dims=[1])
                S_F = torch.clamp(L_F, min=0.0)
                r_F = calculate_rank(S_F, epsilon, hidden_dim)
                
                # Compute subspace similarity
                sim = compute_subspace_similarity(U_K, U_F, r_K, r_F)
                
                results.append({
                    "model": model_id,
                    "layer": layer_idx,
                    "module": module_name,
                    "epsilon": epsilon,
                    "rank_K": r_K,
                    "rank_F": r_F,
                    "null_space_dof_K": hidden_dim - r_K,
                    "null_space_dof_F": hidden_dim - r_F,
                    "hidden_dim": hidden_dim,
                    "subspace_similarity": sim
                })
                
                # Save intermediate results
                df = pd.DataFrame(results)
                df.to_csv(output_file, index=False)
                
                # Clear memory
                del K, U_K, S_K, F, U_F, S_F
                clear_memory()
                
        del model
        del tokenizer
        clear_memory()
        
    logging.info(f"Analysis complete. Results saved to {output_file}")

if __name__ == "__main__":
    run_analysis()
