import torch
import torch.nn as nn
import gc
import pandas as pd
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Any
import os
import sys
import argparse
from dotenv import load_dotenv

load_dotenv()

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.hf_dataset_loader import get_dataloader
from src.models.projector import CovarianceAccumulator, ActivationHook, calculate_rank
from src.utils import clear_memory, get_model_and_tokenizer, get_mlp_layers


def run_analysis():
    parser = argparse.ArgumentParser(description="SVD Rank Analysis of LLM MLP layers")
    parser.add_argument("--model_id", type=str, required=True, help="HuggingFace model ID")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for data loading")
    parser.add_argument("--max_length", type=int, default=128, help="Maximum sequence length")
    parser.add_argument("--device", type=str, default=None, help="Device to use (cuda, mps, cpu)")
    parser.add_argument("--layers", type=str, default="0.5,0.625,0.75", help="Comma-separated layer indices or fractions")
    parser.add_argument("--load_in_8bit", action="store_true", help="Load model in 8-bit")
    parser.add_argument("--load_in_4bit", action="store_true", help="Load model in 4-bit")
    parser.add_argument("--use_flash_attention", action="store_true", help="Use Flash Attention 2")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Data type (float32, bfloat16, float16)")
    parser.add_argument("--dataset_name", type=str, default="concept-guard", help="Dataset name to use")
    parser.add_argument("--sample_sizes", type=str, default="10,50,100,500", help="Comma-separated sample sizes (M)")
    parser.add_argument("--variance_thresholds", type=str, default="0.90,0.95,0.99", help="Comma-separated variance thresholds (epsilon)")
    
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
    
    print(f"Using device: {device}")

    dtype = getattr(torch, args.dtype)
    sample_sizes = [int(x) for x in args.sample_sizes.split(",")]
    variance_thresholds = [float(x) for x in args.variance_thresholds.split(",")]
    
    model_id_safe = args.model_id.replace("/", "_")
    output_file = f"results/svd_rank_analysis_{model_id_safe}.csv"
    
    results = []
    if os.path.exists(output_file):
        print(f"Results already exist at {output_file}. Overwriting.")

    print(f"Loading dataset '{args.dataset_name}'...", flush=True)
    dataloader = get_dataloader(args.dataset_name, batch_size=args.batch_size)
    prompts = []
    for i, batch in enumerate(dataloader):
        if i >= max(sample_sizes):
            break
        if isinstance(batch, (list, tuple)):
            prompts.append(batch[0])
        else:
            prompts.append(batch)
    print(f"Loaded {len(prompts)} prompts", flush=True)

    try:
        model, tokenizer = get_model_and_tokenizer(
            args.model_id, 
            device, 
            load_in_8bit=args.load_in_8bit, 
            load_in_4bit=args.load_in_4bit, 
            use_flash_attention=args.use_flash_attention,
            dtype=dtype
        )
    except Exception as e:
        print(f"Failed to load model {args.model_id}: {e}", flush=True)
        return

    num_layers = 0
    lm = None
    for attr in ["model", "transformer", "language_model"]:
        if hasattr(model, attr):
            lm = getattr(model, attr)
            break
    if lm is None:
        lm = model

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
                num_layers = len(curr)
                break
        elif hasattr(lm, attr):
            num_layers = len(getattr(lm, attr))
            break
    
    if num_layers == 0:
        for name, module in lm.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) > 5:
                num_layers = len(module)
                break
    
    if num_layers == 0:
        raise ValueError("Could not determine number of layers")

    layer_indices = []
    for x in args.layers.split(","):
        if "." in x:
            layer_indices.append(int(num_layers * float(x)))
        else:
            layer_indices.append(int(x))
    
    print(f"Targeting layers: {layer_indices} out of {num_layers}", flush=True)
    
    mlp_layers = get_mlp_layers(model, layer_indices)
    
    hidden_dim = None
    if hasattr(model.config, "hidden_size"):
        hidden_dim = model.config.hidden_size
    elif hasattr(model.config, "text_config") and hasattr(model.config.text_config, "hidden_size"):
        hidden_dim = model.config.text_config.hidden_size
    elif hasattr(model, "lm_head"):
        hidden_dim = model.lm_head.in_features
    
    if hidden_dim is None:
        for module in mlp_layers[0].modules():
            if hasattr(module, "weight") and hasattr(module, "in_features"):
                hidden_dim = module.in_features
                break
    
    if hidden_dim is None:
        raise ValueError("Could not determine hidden dimension")
    
    print(f"Hidden dimension: {hidden_dim}")

    accumulators = {}
    handles = []
    for layer_idx, mlp_module in zip(layer_indices, mlp_layers):
        accumulator = CovarianceAccumulator(hidden_dim, model.device, dtype=torch.float32)
        hook = ActivationHook(accumulator=accumulator)
        handle = mlp_module.register_forward_hook(hook)
        accumulators[layer_idx] = accumulator
        handles.append(handle)
        
    count = 0
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length).to(model.device)
        with torch.no_grad():
            model(**inputs)
        
        count += 1
        if count % 50 == 0:
            print(f"  Processed {count}/{len(prompts)} prompts", flush=True)
        
        if count in sample_sizes:
            print(f"  Computing SVD for M={count}...", flush=True)
            for layer_idx in layer_indices:
                accumulator = accumulators[layer_idx]
                K = accumulator.get_covariance()
                U, S, Vh = torch.linalg.svd(K.to(torch.float32))
                
                for epsilon in variance_thresholds:
                    r = calculate_rank(S, epsilon, hidden_dim)
                    
                    results.append({
                        "model": args.model_id,
                        "layer": layer_idx,
                        "M": count,
                        "epsilon": epsilon,
                        "rank": r,
                        "null_space_dof": hidden_dim - r,
                        "hidden_dim": hidden_dim
                    })
    
    for handle in handles:
        handle.remove()
        
    del model
    del tokenizer
    clear_memory()
    
    df = pd.DataFrame(results)
    os.makedirs("results", exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")
    return df

if __name__ == "__main__":
    run_analysis()
