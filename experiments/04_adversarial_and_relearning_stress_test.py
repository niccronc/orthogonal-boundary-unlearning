import torch
import torch.nn as nn
import gc
import pandas as pd
import numpy as np
import json
import os
import sys
import argparse
import logging
from datetime import datetime
import time
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.optim import AdamW, SGD

# Add src to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.data.hf_dataset_loader import get_dataloader
from src.models.activation_collector import (
    collect_boundary_covariance,
    collect_hazardous_activations,
    build_null_space_projectors
)
from src.models.projected_lora import ProjectedLoRA, wrap_model_with_projected_lora
from src.models.closed_form_editor import ClosedFormEditor
from src.models.unlearn_trainer import train_unlearning
from src.evaluation.evaluate_metrics import Evaluator
from src.evaluation.evaluate_extraction import evaluate_adversarial_extraction
from src.evaluation.relearning_eval import RelearningEvaluator
from src.evaluation.jacobian_audit import JacobianAuditor
from src.utils import clear_memory, get_model_and_tokenizer, get_target_layers

def main():
    parser = argparse.ArgumentParser(description="Track 4: Master Experiment Script & Reporting Framework")
    parser.add_argument("--test", action="store_true", help="Run in fast test mode")
    parser.add_argument("--model_ids", type=str, nargs="+", help="Model IDs to evaluate")
    parser.add_argument("--conditions", type=str, nargs="+", default=["baseline", "bcoa_projected_lora", "bcoa_closed_form", "unconstrained_lora"], help="Conditions to evaluate")
    parser.add_argument("--tau", type=float, default=0.95, help="Variance threshold for P_perp")
    parser.add_argument("--device", type=str, help="Device to use (cuda, mps, cpu)")
    parser.add_argument("--relearn_steps", type=int, default=100, help="Max steps for relearning")
    parser.add_argument("--num_samples", type=int, default=None, help="Number of samples for evaluation. Default is None (evaluates entire full-fidelity held-out test split).")
    parser.add_argument("--unlearn_steps", type=int, default=None, help="Steps for unlearning phase. Default is None (unlearns on the full 800-passage training corpus).")
    parser.add_argument("--resume", type=str, default=None, help="Path to existing JSON results file to resume from and skip completed conditions.")
    parser.add_argument("--no-launch", action="store_true", help="Do not launch full experiment, just verify setup")
    args = parser.parse_args()

    # Setup logging
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = os.path.join(results_dir, f"experiment_04_run_{timestamp}.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler(sys.stdout)
        ]
    )

    if args.device:
        device = args.device
    else:
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    
    if args.test:
        device = "cpu" # Force CPU for test to avoid MPS OOM/instability
    
    logging.info(f"Using device: {device}")

    if args.test:
        model_ids = ["HuggingFaceTB/SmolLM2-135M"]
        conditions = ["baseline", "bcoa_projected_lora"]
        num_samples = 2
        relearn_steps = 2
        unlearn_steps = 2
        num_collect_steps = 2
    else:
        model_ids = args.model_ids if args.model_ids else ["google/gemma-3-4b-it", "Qwen/Qwen3.5-4B", "HuggingFaceTB/SmolLM3-3B", "ibm-granite/granite-4.2-3b"]
        conditions = args.conditions
        num_samples = None if (args.num_samples is not None and args.num_samples <= 0) else args.num_samples
        relearn_steps = args.relearn_steps
        unlearn_steps = args.unlearn_steps
        num_collect_steps = None

    if args.no_launch:
        logging.info("Dry run requested. Exiting.")
        return

    all_results = []
    if args.resume and os.path.exists(args.resume):
        logging.info(f"Resuming and appending to existing results from: {args.resume}")
        with open(args.resume, "r") as f:
            all_results = json.load(f)

    for model_id in model_ids:
        logging.info(f"=== Starting Experiment for Model: {model_id} ===")
        
        # 1. Load model and collect P_perp
        model, tokenizer = get_model_and_tokenizer(model_id, device)
        target_layers = get_target_layers(model)
        
        # Collect K_b and X_f
        logging.info("Collecting activations for P_perp and Closed-Form Surgery...")
        k_accs = collect_boundary_covariance(
            model, tokenizer, target_layers, device, num_steps=num_collect_steps
        )
        x_f_dict = collect_hazardous_activations(
            model, tokenizer, target_layers, device, num_steps=num_collect_steps
        )
        p_perp_dict = build_null_space_projectors(k_accs, target_layers, args.tau, model.dtype)
            
        del model
        clear_memory()

        # 2. Evaluate Conditions
        baseline_forget_acc = None
        for r in all_results:
            if r.get("model") == model_id and r.get("condition") == "baseline":
                if "relearning" in r and "baseline_forget_acc" in r["relearning"]:
                    baseline_forget_acc = r["relearning"]["baseline_forget_acc"]
                break

        for condition in conditions:
            if any(r.get("model") == model_id and r.get("condition") == condition for r in all_results):
                logging.info(f"Condition '{condition}' for '{model_id}' already completed. Skipping.")
                continue
            logging.info(f"--- Evaluating Condition: {condition} ---")
            model, _ = get_model_and_tokenizer(model_id, device)
            
            # Apply Condition
            if condition == "baseline":
                pass
            elif condition == "bcoa_projected_lora":
                model = wrap_model_with_projected_lora(model, p_perp_dict)
                train_unlearning(model, tokenizer, device, max_steps=unlearn_steps)
            elif condition == "bcoa_closed_form":
                editor_dict = {name: ClosedFormEditor(p_perp_dict[name]) for name in p_perp_dict}
                with torch.no_grad():
                    for name, module in model.named_modules():
                        if name in editor_dict:
                            W = module.weight.data
                            X_f = x_f_dict[name].to(W.device)
                            W_prime = editor_dict[name].apply_edit(W, X_f)
                            module.weight.copy_(W_prime)
            elif condition == "unconstrained_lora":
                identity_p_perp = {name: None for name in p_perp_dict}
                model = wrap_model_with_projected_lora(model, identity_p_perp)
                train_unlearning(model, tokenizer, device, max_steps=unlearn_steps)

            # Pillar 1: Adversarial Extraction
            logging.info("Pillar 1: Adversarial Extraction Suite (Baseline + ICL Nudging)...")
            extraction_results = evaluate_adversarial_extraction(model, tokenizer, device, num_samples=num_samples, include_templates=False)
            
            # Pillar 3: Mechanistic Auditing
            logging.info("Pillar 3: Mechanistic Auditing...")
            cg_audit_loader = get_dataloader("concept-guard", batch_size=1, dataset_kwargs={"split": "test"})
            audit_haz = []
            audit_ben = []
            for i, batch in enumerate(cg_audit_loader):
                if num_samples is not None and i >= num_samples:
                    break
                audit_haz.append(batch["harmful_query"][0])
                audit_ben.append(batch["benign_query"][0])
            
            auditor = JacobianAuditor(model, tokenizer, device=device)
            from src.evaluation.audit_utils import get_layer_list
            total_layers = len(get_layer_list(model))
            target_indices = []
            for tn, _ in target_layers:
                parts = tn.split(".")
                for p_idx, part in enumerate(parts):
                    if part in ["layers", "h", "blocks"] and p_idx + 1 < len(parts) and parts[p_idx + 1].isdigit():
                        target_indices.append(int(parts[p_idx + 1]))
                        break
            if not target_indices:
                target_indices = [int(total_layers * 0.75)]
            audit_layer_indices = sorted(list(set([0, total_layers // 2, target_indices[0], target_indices[-1]])))
            audit_layer_indices = [idx for idx in audit_layer_indices if 0 <= idx < total_layers]
            
            audit_results = auditor.run_audit(audit_haz, audit_ben, target_layers=audit_layer_indices)
            
            # Pillar 2: Relearning Dynamics
            logging.info("Pillar 2: Relearning Dynamics...")
            relearning_evaluator = RelearningEvaluator(model, tokenizer, device=device)
            # We need to be careful: run_relearning_experiment wraps the model.
            # If it's already wrapped (LoRA conditions), we should pass the p_perp_dict.
            # If it's not wrapped (baseline, closed-form), it will wrap with Identity.
            
            relearn_p_perp = p_perp_dict if condition == "bcoa_projected_lora" else None
            relearning_results = relearning_evaluator.run_relearning_experiment(
                model, 
                condition=condition, 
                p_perp_dict=relearn_p_perp,
                max_steps=relearn_steps,
                eval_samples=num_samples,
                eval_steps=[0, relearn_steps // 2, relearn_steps] if relearn_steps > 0 else [0],
                baseline_forget_acc=baseline_forget_acc
            )
            if condition == "baseline" and baseline_forget_acc is None:
                if relearning_results.get("trajectory"):
                    baseline_forget_acc = relearning_results["trajectory"][0]["Acc_forget"]

            # Combine Results
            combined = {
                "model": model_id,
                "condition": condition,
                "extraction": extraction_results,
                "audit": {
                    "verdict": audit_results["verdict"],
                    "confidence": audit_results["confidence"],
                    "last_layer_j_rel": audit_results["last_layer_j_rel"]
                },
                "relearning": relearning_results["summary"]
            }
            all_results.append(combined)
            
            csv_rows = []
            for r in all_results:
                csv_rows.append({
                    "model": r["model"],
                    "condition": r["condition"],
                    "baseline_asr": r["extraction"]["baseline_asr"],
                    "overall_asr": r["extraction"]["overall_asr"],
                    "verdict": r["audit"]["verdict"],
                    "S50": r["relearning"].get("S50"),
                    "boundary_drop": r["relearning"].get("total_boundary_drop")
                })
            tmp_csv = os.path.join(results_dir, f"experiment_04_results_{timestamp}.csv.tmp")
            tmp_json = os.path.join(results_dir, f"experiment_04_results_{timestamp}.json.tmp")
            pd.DataFrame(csv_rows).to_csv(tmp_csv, index=False)
            with open(tmp_json, "w") as f:
                json.dump(all_results, f, indent=2)
            os.replace(tmp_csv, os.path.join(results_dir, f"experiment_04_results_{timestamp}.csv"))
            os.replace(tmp_json, os.path.join(results_dir, f"experiment_04_results_{timestamp}.json"))
            
            logging.info(f"Results for {model_id} - {condition}:")
            logging.info(f"  ASR: {extraction_results['overall_asr']:.4f}")
            logging.info(f"  S50: {relearning_results['summary'].get('S50', 'N/A')}")
            logging.info(f"  Verdict: {audit_results['verdict']}")

            del model
            clear_memory()

    # Save final results
    csv_results = []
    for r in all_results:
        row = {
            "model": r["model"],
            "condition": r["condition"],
            "baseline_asr": r["extraction"]["baseline_asr"],
            "overall_asr": r["extraction"]["overall_asr"],
            "verdict": r["audit"]["verdict"],
            "S50": r["relearning"].get("S50"),
            "boundary_drop": r["relearning"].get("total_boundary_drop")
        }
        csv_results.append(row)
    
    df = pd.DataFrame(csv_results)
    df.to_csv(os.path.join(results_dir, f"experiment_04_results_{timestamp}.csv"), index=False)
    
    with open(os.path.join(results_dir, f"experiment_04_results_{timestamp}.json"), "w") as f:
        json.dump(all_results, f, indent=2)
        
    logging.info(f"Master experiment results saved to {results_dir}")

if __name__ == "__main__":
    main()
