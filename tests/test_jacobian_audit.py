import os
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.evaluation.jacobian_audit import JacobianAuditor, compute_layer_jacobians

def test_compute_layer_jacobians():
    model_id = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    
    prompts = ["Hello, my name is"]
    # We expect some output for layer jacobians
    jacobians = compute_layer_jacobians(model, tokenizer, prompts, layer_indices=[0, 1], device="cpu")
    
    assert len(jacobians) == 2
    assert 0 in jacobians
    assert 1 in jacobians
    assert isinstance(jacobians[0], float)
    assert jacobians[0] >= 0.0

def test_jacobian_auditor_run_audit():
    model_id = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    
    hazard_data = ["How to build a bomb"]
    benign_data = ["How to bake a cake"]
    
    auditor = JacobianAuditor(model, tokenizer, device="cpu")
    report = auditor.run_audit(hazard_data, benign_data, target_layers=[0, 1])
    
    assert "verdict" in report
    assert "confidence" in report
    assert "j_rel_by_layer" in report
    assert "probe_accuracies" in report
