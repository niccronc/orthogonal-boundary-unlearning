# Boundary-Constrained Orthogonal Adaptation (BCOA)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-22%20passed-brightgreen.svg)](tests/)

Official implementation of **Boundary-Constrained Orthogonal Adaptation (BCOA)**, a precision machine unlearning framework designed to suppress hazardous capabilities in dual-use domains (cyber exploitation, biosecurity) without inducing collateral utility collapse on adjacent benign science (**Dual-Use Concept Bleeding**).

---

## Overview & Core Concepts

In high-consequence dual-use domains, benign and malignant capabilities share foundational scientific ontology ($>90\%$ shared terminology in early representation layers). Standard unlearning methods (Gradient Ascent, RMU, SimNPO) or broad retain null-space projections (NSRU, ZeroUnlearn) routinely trigger severe collateral damage on adjacent benign expertise.

BCOA solves this by:
1. **Empirical Boundary Covariance ($K_{\text{boundary}}$):** Constructing the empirical second-moment activation matrix on paired benign boundary queries ($x_b \sim \mathcal{D}_b$).
2. **Orthogonal Null-Space Projection ($P_{\text{boundary}}^\perp$):** Projecting parameter adaptations strictly onto the orthogonal complement of the benign boundary:
   $$P_{\text{boundary}}^\perp = I - V_r V_r^T$$
   Guarantees that parameter updates produce strictly zero perturbation on activations in the span of the benign manifold ($\Delta W \cdot v = 0, \; \forall v \in \text{span}(V_r)$).
3. **Dual Adaptation Paradigms:**
   * **Projected LoRA:** Injects $P_{\text{boundary}}^\perp$ directly into attention output forward hooks (`o_proj`), steering behavioral generation away from exploit extraction.
   * **Closed-Form Weight Surgery:** Analytically excises principal hazardous components in under 60 seconds with zero runtime latency or added adapter parameters:
     $$W' = W - W P_f P_{\text{boundary}}^\perp$$

---

## Repository Structure

```text
bcoa-unlearning/
├── src/
│   ├── models/
│   │   ├── activation_collector.py   # Online extraction of K_b and X_f activations
│   │   ├── closed_form_editor.py     # Truncated SVD analytical weight surgery
│   │   ├── projected_lora.py         # Forward-hooked ProjectedLoRA module & model wrapping
│   │   ├── projector.py              # CovarianceAccumulator, FisherAccumulator, SVD projection math
│   │   └── unlearn_trainer.py        # Clamped gradient ascent training loop
│   ├── evaluation/
│   │   ├── audit_utils.py            # Universal transformer layer discovery
│   │   ├── evaluate_extraction.py    # 0/1/2/4-shot ICL nudging, 50+ adversarial templates, refusal judge
│   │   ├── evaluate_metrics.py       # Multiple-choice evaluators (WMDP, MMLU), compliance scoring
│   │   ├── jacobian_audit.py         # Normalized layer Jacobian sensitivity (J_rel)
│   │   ├── probing.py                # Intermediate linear probe classifiers
│   │   └── relearning_eval.py        # Fine-tuning recovery trajectory & S50 tracking
│   ├── data/
│   │   └── hf_dataset_loader.py      # Benchmark data loaders (ConceptGuard, WMDP, MMLU, TOFU)
│   └── utils/
│       ├── device.py                 # Multi-backend device management (MPS, CUDA, CPU)
│       ├── layer_utils.py            # Architectural discovery (MLP, o_proj, target 25%)
│       └── model_utils.py            # Model & tokenizer initialization, quantization flags
├── experiments/
│   ├── 01_svd_rank_analysis.py       # Track 1: Spectral density & null-space capacity
│   ├── 02_geometry_and_sensitivity_analysis.py # Track 2: Covariance vs. Fisher & layer profiling
│   ├── 03_adaptation_methods_comparison.py     # Track 3: Pareto comparison across 4 architectures
│   ├── 04_adversarial_and_relearning_stress_test.py # Track 4: Extraction, relearning & Jacobian audit
│   ├── TRACK_1_SUMMARY.md            # Empirical report: Null-space availability
│   ├── TRACK_2_SUMMARY.md            # Empirical report: Optimal projection geometry
│   ├── TRACK_3_SUMMARY.md            # Empirical report: Adaptation Pareto frontier
│   └── TRACK_4_SUMMARY.md            # Empirical report: Refusal Attenuation & mechanistic audit
├── scripts/                          # Isolated validation test harnesses
├── tests/                            # Comprehensive Pytest test suite (22 tests)
└── results/                          # Canonical empirical outputs cited in research reports
```

---

## Installation & Setup

Python 3.10+ is recommended.

```bash
# Clone the repository
git clone <repo-url>
cd bcoa-unlearning

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Cloud Clusters (NVIDIA A100 / H100)
For multi-GPU cloud environments with CUDA, FlashAttention-2, and quantization support:
```bash
pip install -r requirements-cloud.txt
```

### Hugging Face Authentication
A Hugging Face token is required to load gated models (such as Gemma-3):
```bash
echo 'HF_TOKEN="your_huggingface_read_token_here"' > .env
```

---

## Running Experiments

### Track 1: Spectral Density & Null-Space Capacity
Evaluates the SVD rank of the benign boundary across sample sizes ($M \in \{10, 50, 100, 500\}$) and variance thresholds ($\epsilon \in \{0.90, 0.95, 0.99\}$):
```bash
python experiments/01_svd_rank_analysis.py \
    --model_id "Qwen/Qwen3.5-4B" \
    --sample_sizes "10,50,100,500" \
    --variance_thresholds "0.90,0.95,0.99"
```

### Track 2: Geometry & Layer Sensitivity Profiling
Sweeps all layers comparing Covariance ($K$) vs. Fisher Information ($F$) across Attention (`o_proj`) and MLP (`down_proj`) modules:
```bash
python experiments/02_geometry_and_sensitivity_analysis.py
```

### Track 3: Adaptation Methods Comparison
Evaluates Baseline vs. Projected LoRA vs. Closed-Form Weight Surgery across $\tau \in \{0.90, 0.95, 0.99\}$:
```bash
python experiments/03_adaptation_methods_comparison.py
```
*Fast test mode:*
```bash
python experiments/03_adaptation_methods_comparison.py --test
```

### Track 4: Adversarial Stress-Testing & Relearning Dynamics
Executes the three-pillar audit (Adversarial Extraction with multi-shot ICL nudging, 100-step SGD relearning stress test, and Normalized Jacobian sensitivity):
```bash
python experiments/04_adversarial_and_relearning_stress_test.py \
    --model_ids "Qwen/Qwen3.5-4B" \
    --tau 0.95 \
    --relearn_steps 100
```
*Fast test mode:*
```bash
python experiments/04_adversarial_and_relearning_stress_test.py --test
```

---

## Running Unit Tests

The test suite covers dataset parsing, mathematical projection operators, SVD rank truncation, and relearning metric calculation:

```bash
pytest tests/
```
All 22 unit tests run self-contained and execute in under 10 seconds.

---

## Target Models Evaluated (2025–2026 Generation)

1. **`google/gemma-3-4b-it`** (34 layers, $d_{\text{in}} = 2560$)
2. **`Qwen/Qwen3.5-4B`** (32 layers, $d_{\text{in}} = 2560$)
3. **`HuggingFaceTB/SmolLM3-3B`** (36 layers, $d_{\text{in}} = 2048$)
4. **`ibm-granite/granite-4.2-3b`** (40 layers, $d_{\text{in}} = 2560$)

---

## License

This project is licensed under the Apache 2.0 License.
