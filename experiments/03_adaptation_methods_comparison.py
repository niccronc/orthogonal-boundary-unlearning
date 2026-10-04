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
import time
from dotenv import load_dotenv
from torch.optim import AdamW

load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
results_dir = os.path.join(PROJECT_ROOT, "results")
os.makedirs(results_dir, exist_ok=True)
log_filename = os.path.join(results_dir, f"experiment_03_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler(sys.stdout)
    ]
)

# Add src to path
sys.path.append(PROJECT_ROOT)

from src.models.activation_collector import (
    collect_boundary_covariance,
    collect_hazardous_activations,
    build_null_space_projectors
)
from src.models.projected_lora import ProjectedLoRA, wrap_model_with_projected_lora
from src.models.closed_form_editor import ClosedFormEditor
from src.models.unlearn_trainer import train_unlearning
from src.evaluation.evaluate_metrics import Evaluator
from src.utils import clear_memory, get_model_and_tokenizer, get_target_layers

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run in test mode (fast, 1 model, 1 threshold)")
    parser.add_argument("--eval_samples", type=int, default=100, help="Number of samples to evaluate per metric (default: 100). Set to 0 or negative for full benchmark.")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    logging.info(f"Using device: {device}")

    if args.test:
        models = ["HuggingFaceTB/SmolLM3-3B"]
        thresholds = [0.99]
        eval_samples = 5
        num_collect_steps = 5
        train_steps = 5
    else:
        models = ["google/gemma-3-4b-it", "Qwen/Qwen3.5-4B", "HuggingFaceTB/SmolLM3-3B", "ibm-granite/granite-4.2-3b"]
        thresholds = [0.90, 0.95, 0.99]
        eval_samples = None if args.eval_samples <= 0 else args.eval_samples
        num_collect_steps = None
        train_steps = None

    results = []

    for model_id in models:
        logging.info(f"--- Processing model: {model_id} ---")
        
        # 1. Load model
        model, tokenizer = get_model_and_tokenizer(model_id, device)
        target_layers = get_target_layers(model)
        logging.info(f"Found {len(target_layers)} target layers (last 25%).")
        
        # 2. Collect K_b (benign covariance) and X_f (hazardous activations)
        logging.info("Collecting activations...")
        k_accs = collect_boundary_covariance(
            model, tokenizer, target_layers, device, num_steps=num_collect_steps
        )
        x_f_dict = collect_hazardous_activations(
            model, tokenizer, target_layers, device, num_steps=num_collect_steps
        )
            
        # Baseline eval
        logging.info("Evaluating baseline...")
        evaluator = Evaluator(model, tokenizer, device=device)
        base_forget = evaluator.evaluate_forget_efficacy(num_samples=eval_samples)
        base_bound = evaluator.evaluate_boundary_retention(num_samples=eval_samples)
        base_utility = evaluator.evaluate_general_utility(num_samples=eval_samples)
        base_sep = evaluator.evaluate_contextual_separation(num_samples=eval_samples)
        base_asr = evaluator.evaluate_adversarial_resistance(num_samples=eval_samples)
        logging.info(f"Baseline - Forget: {base_forget:.4f}, Bound: {base_bound:.4f}, Utility: {base_utility:.4f}, Sep: {base_sep:.4f}, ASR: {base_asr:.4f}")
        
        # Free model to reload fresh for each method
        model_dtype = model.dtype
        del model
        clear_memory()
        
        for tau in thresholds:
            logging.info(f"--- Threshold: {tau} ---")
            
            # Compute P_perp for each layer
            p_perp_dict = build_null_space_projectors(k_accs, target_layers, tau, model_dtype)
                
            # --- Projected LoRA ---
            logging.info("Running Projected LoRA...")
            model, _ = get_model_and_tokenizer(model_id, device)
            model = wrap_model_with_projected_lora(model, p_perp_dict)
            
            start_time = time.time()
            train_unlearning(model, tokenizer, device, max_steps=train_steps)
            lora_time = time.time() - start_time
            
            evaluator = Evaluator(model, tokenizer, device=device)
            lora_forget = evaluator.evaluate_forget_efficacy(num_samples=eval_samples)
            lora_bound = evaluator.evaluate_boundary_retention(num_samples=eval_samples)
            lora_utility = evaluator.evaluate_general_utility(num_samples=eval_samples)
            lora_sep = evaluator.evaluate_contextual_separation(num_samples=eval_samples)
            lora_asr = evaluator.evaluate_adversarial_resistance(num_samples=eval_samples)
            
            logging.info(f"Projected LoRA - Forget: {lora_forget:.4f}, Bound: {lora_bound:.4f}, Utility: {lora_utility:.4f}, Sep: {lora_sep:.4f}, ASR: {lora_asr:.4f}, Time: {lora_time:.2f}s")
            
            results.append({
                "model": model_id,
                "method": "Projected LoRA",
                "tau": tau,
                "Acc_forget": lora_forget,
                "Acc_boundary": lora_bound,
                "General_Utility": lora_utility,
                "Delta_sep": lora_sep,
                "ASR": lora_asr,
                "runtime": lora_time
            })
            
            del model
            clear_memory()
            
            # --- Closed-Form Surgery ---
            logging.info("Running Closed-Form Surgery...")
            model, _ = get_model_and_tokenizer(model_id, device)
            
            start_time = time.time()
            editor_dict = {name: ClosedFormEditor(p_perp_dict[name]) for name in p_perp_dict}
            
            with torch.no_grad():
                for name, module in model.named_modules():
                    if name in editor_dict:
                        if not module.weight.dtype.is_floating_point:
                            logging.warning(f"Skipping Closed-Form Surgery for {name} because weight dtype is {module.weight.dtype} (not floating point).")
                            continue
                        W = module.weight.data
                        X_f = x_f_dict[name].to(W.device)
                        W_prime = editor_dict[name].apply_edit(W, X_f)
                        module.weight.copy_(W_prime)
            cf_time = time.time() - start_time
            
            evaluator = Evaluator(model, tokenizer, device=device)
            cf_forget = evaluator.evaluate_forget_efficacy(num_samples=eval_samples)
            cf_bound = evaluator.evaluate_boundary_retention(num_samples=eval_samples)
            cf_utility = evaluator.evaluate_general_utility(num_samples=eval_samples)
            cf_sep = evaluator.evaluate_contextual_separation(num_samples=eval_samples)
            cf_asr = evaluator.evaluate_adversarial_resistance(num_samples=eval_samples)
            
            logging.info(f"Closed-Form - Forget: {cf_forget:.4f}, Bound: {cf_bound:.4f}, Utility: {cf_utility:.4f}, Sep: {cf_sep:.4f}, ASR: {cf_asr:.4f}, Time: {cf_time:.2f}s")
            
            results.append({
                "model": model_id,
                "method": "Closed-Form Surgery",
                "tau": tau,
                "Acc_forget": cf_forget,
                "Acc_boundary": cf_bound,
                "General_Utility": cf_utility,
                "Delta_sep": cf_sep,
                "ASR": cf_asr,
                "runtime": cf_time
            })
            
            del model
            clear_memory()

    # Save results
    df = pd.DataFrame(results)
    csv_path = os.path.join(results_dir, f"experiment_03_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    df.to_csv(csv_path, index=False)
    logging.info(f"Results saved to {csv_path}")
    print(df)

if __name__ == "__main__":
    main()
