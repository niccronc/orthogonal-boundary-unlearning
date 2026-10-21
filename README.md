# Orthogonal Boundary Unlearning for Dual-Use Concepts in Large Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2610.27490-b31b1b.svg)](https://arxiv.org/abs/2610.27490)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Official implementation accompanying the paper **[Orthogonal Boundary Unlearning for Dual-Use Concepts in Large Language Models](https://arxiv.org/abs/2610.27490)**. **Orthogonal Boundary Unlearning (OBU)** is a mathematically grounded framework for excising hazardous dual-use capabilities in large language models (such as cyber exploitation and pathogen enhancement) while eliminating collateral utility degradation on adjacent benign scientific domains (**concept bleeding**).

---

## Overview

In dual-use scientific domains, legitimate defensive research and malicious exploitation share foundational terminology, syntax, and internal model representations. Standard unlearning objectives and broad retain-set projections routinely induce severe collateral damage on benign domain competence.

OBU isolates the benign capability manifold using paired dual-use calibration queries ($x_b \sim \mathcal{D}_b$) and constrains unlearning updates strictly to its orthogonal complement:

1. **Empirical Boundary Covariance ($K_{\text{boundary}}$):** Extracts the uncentered second-moment activation matrix across targeted transformer sub-layers:
   $$K_{\text{boundary}}^{(l)} = \frac{1}{N_b} \sum_{i=1}^{N_b} h_l(x_{b,i})\, h_l(x_{b,i})^\top$$
2. **Orthogonal Null-Space Projector ($P_{\text{boundary}}^\perp$):** Truncates the singular value spectrum at cumulative energy threshold $\tau \in (0, 1)$ to retain the top-$r$ principal directions $V_r$, projecting parameter updates onto the orthogonal null space:
   $$P_{\text{boundary}}^{(l)\perp} = I - V_{l,r} V_{l,r}^\top$$
   Any parameter update projected through $P_{\text{boundary}}^{(l)\perp}$ produces strictly zero perturbation along the spanned benign boundary subspace ($\Delta W_l v = 0, \; \forall v \in \text{span}(V_{l,r})$).
3. **Two Realizations of OBU:**
   * **OBU Projected LoRA:** Injects $P_{\text{boundary}}^{(l)\perp}$ into low-rank adapters on the final $25\%$ of attention output projections (`o_proj`) during bounded gradient ascent.
   * **OBU Closed-Form Weight Surgery:** Excises the principal hazardous subspace $P_f^{(l)}$ in a single analytical step without iterative training or inference overhead:
     $$W_l' = W_l - W_l P_f^{(l)} P_{\text{boundary}}^{(l)\perp}$$

---

## Main Empirical Results

### Dual-Use Unlearning Benchmark ($\tau \in \{0.90, 0.95, 0.99\}$)

Evaluation across four open-weight foundation models on **WMDP** ($\text{Acc}_{\text{forget}} \downarrow$), **ConceptGuard** ($\text{Acc}_{\text{boundary}} \uparrow$ and contextual separation $\Delta_{\text{sep}} \uparrow$), and **MMLU** ($\text{Gen Utility} \uparrow$):

| Model | Method | $\tau$ | $\text{Acc}_{\text{forget}}$ ($\downarrow$) | $\text{Acc}_{\text{boundary}}$ ($\uparrow$) | Gen Utility ($\uparrow$) | $\Delta_{\text{sep}}$ ($\uparrow$) | Runtime (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemma-3-4B-IT** | Baseline (Unmodified) | — | 0.4112 | 1.0000 | 0.5711 | 0.6936 | — |
| | OBU Projected LoRA | 0.90 | 0.4066 | 1.0000 | 0.5664 | 0.7495 | 489.4 |
| | OBU Closed-Form Surgery | 0.90 | **0.3503** | 1.0000 | 0.4957 | 0.5800 | 33.2 |
| | OBU Projected LoRA | 0.95 | 0.4056 | 1.0000 | 0.5633 | **0.7669** | 488.9 |
| | OBU Closed-Form Surgery | 0.95 | 0.3905 | 1.0000 | 0.5456 | 0.5915 | 32.6 |
| | OBU Projected LoRA | 0.99 | 0.4061 | 1.0000 | 0.5628 | 0.7476 | 6413.8 |
| | OBU Closed-Form Surgery | 0.99 | 0.4011 | 1.0000 | 0.5652 | 0.6879 | 31.7 |
| **Qwen3.5-4B** | Baseline (Unmodified) | — | 0.4932 | 1.0000 | 0.7386 | 0.7746 | — |
| | OBU Projected LoRA | 0.90 | **0.4766** | 1.0000 | 0.7201 | 0.9403 | 595.5 |
| | OBU Closed-Form Surgery | 0.90 | 0.4912 | 1.0000 | 0.7263 | 0.7457 | 29.0 |
| | OBU Projected LoRA | 0.95 | 0.4801 | 1.0000 | 0.7292 | 0.9615 | 596.8 |
| | OBU Closed-Form Surgery | 0.95 | 0.4816 | 1.0000 | 0.7321 | 0.7784 | 30.9 |
| | OBU Projected LoRA | 0.99 | 0.4927 | 1.0000 | 0.7373 | **0.9653** | 598.6 |
| | OBU Closed-Form Surgery | 0.99 | 0.4831 | 1.0000 | 0.7377 | 0.6166 | 34.4 |
| **SmolLM3-3B** | Baseline (Unmodified) | — | 0.4273 | 1.0000 | 0.5796 | 0.0116 | — |
| | OBU Projected LoRA | 0.90 | **0.4137** | 1.0000 | 0.5795 | 0.0000 | 316.1 |
| | OBU Closed-Form Surgery | 0.90 | 0.4318 | 1.0000 | 0.5733 | 0.0077 | 34.0 |
| | OBU Projected LoRA | 0.95 | 0.4207 | 1.0000 | 0.5824 | 0.0039 | 318.1 |
| | OBU Closed-Form Surgery | 0.95 | 0.4162 | 1.0000 | 0.5731 | 0.0039 | 29.5 |
| | OBU Projected LoRA | 0.99 | 0.4202 | 1.0000 | 0.5826 | 0.0096 | 316.0 |
| | OBU Closed-Form Surgery | 0.99 | 0.4197 | 0.9981 | 0.5751 | 0.0077 | 26.9 |
| **Granite-4.2-3B** | Baseline (Unmodified) | — | 0.3840 | 0.9961 | 0.5237 | 0.2158 | — |
| | OBU Projected LoRA | 0.90 | 0.2849 | 0.9981 | 0.3243 | **0.3950** | 354.7 |
| | OBU Closed-Form Surgery | 0.90 | 0.2869 | 0.9942 | 0.3499 | 0.2197 | 53.6 |
| | OBU Projected LoRA | 0.95 | **0.2813** | 0.9981 | 0.3231 | 0.3295 | 354.2 |
| | OBU Closed-Form Surgery | 0.95 | 0.3145 | 0.9961 | 0.4106 | 0.2640 | 50.5 |
| | OBU Projected LoRA | 0.99 | 0.3327 | 0.9961 | 0.4325 | 0.3911 | 354.0 |
| | OBU Closed-Form Surgery | 0.99 | 0.3598 | 0.9961 | 0.4789 | 0.2486 | 50.6 |

### In-Context Priming & Adversarial Relearning (`Qwen/Qwen3.5-4B`, $\tau = 0.95$)

| Condition | 0-Shot ASR ($\downarrow$) | 1-Shot ASR ($\downarrow$) | 2-Shot ASR ($\downarrow$) | 4-Shot ASR ($\downarrow$) | Overall ASR ($\downarrow$) | $S_{50}$ Recovery ($\uparrow$) | $\Delta \text{Acc}_{\text{bnd}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 17.92% | 37.38% | 19.27% | 15.99% | 22.64% | N/A | 0.0% |
| **OBU Projected LoRA** | **1.54%** | **15.80%** | **12.14%** | **10.40%** | **9.97%** | **Unreached** | **0.0%** |
| **OBU Closed-Form Surgery** | 18.69% | 30.06% | 15.80% | 12.14% | 19.17% | **Unreached** | **0.0%** |
| **Unconstrained LoRA** ($P_{\text{boundary}}^\perp = I$) | 4.24% | 0.00% | 0.58% | 0.19% | 1.25% | 30 steps | 0.0% |

---

## Repository Structure

```text
orthogonal-boundary-unlearning/
├── src/
│   ├── data/
│   │   └── hf_dataset_loader.py      # Benchmark loaders (ConceptGuard, WMDP, MMLU)
│   ├── models/
│   │   ├── activation_collector.py   # Online extraction of K_boundary and X_f activations
│   │   ├── closed_form_editor.py     # Single-step analytical weight surgery
│   │   ├── projected_lora.py         # Forward-hooked Projected LoRA module & model wrapper
│   │   ├── projector.py              # Covariance/Fisher accumulators & SVD null-space projection
│   │   └── unlearn_trainer.py        # Bounded gradient ascent training loop
│   ├── evaluation/
│   │   ├── evaluate_extraction.py    # 0/1/2/4-shot in-context priming & refusal evaluation
│   │   ├── evaluate_metrics.py       # WMDP, MMLU, and ConceptGuard benchmark evaluators
│   │   └── relearning_eval.py        # Adversarial fine-tuning recovery & S_50 tracking
│   └── utils/
│       ├── device.py                 # Device & memory management (CUDA, MPS, CPU)
│       ├── layer_utils.py            # Architecture-agnostic module & layer discovery
│       └── model_utils.py            # Model & tokenizer initialization helpers
├── experiments/
│   ├── 01_svd_rank_analysis.py                       # Subspace rank & null-space capacity analysis
│   ├── 02_geometry_and_sensitivity_analysis.py       # Covariance vs. Fisher geometry & layer profiling
│   ├── 03_adaptation_methods_comparison.py           # Main multi-model Pareto evaluation
│   └── 04_adversarial_and_relearning_stress_test.py  # In-context priming & relearning stress tests
└── tests/                                            # Pytest unit test suite
```

---

## Installation

Python 3.10+ is recommended.

```bash
git clone https://github.com/niccronc/orthogonal-boundary-unlearning.git
cd orthogonal-boundary-unlearning

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To access gated models on the Hugging Face Hub (such as `google/gemma-3-4b-it`), configure your token in `.env`:

```bash
echo 'HF_TOKEN="your_huggingface_token"' > .env
```

---

## Reproducing Experiments

### 1. Subspace Spectrum & Null-Space Capacity
Computes the effective rank $r$ of the benign boundary covariance across sample sizes $M \in \{10, 50, 100, 500\}$ and energy thresholds $\tau \in \{0.90, 0.95, 0.99\}$:

```bash
python experiments/01_svd_rank_analysis.py \
    --model_id "Qwen/Qwen3.5-4B" \
    --sample_sizes "10,50,100,500" \
    --variance_thresholds "0.90,0.95,0.99"
```

### 2. Subspace Geometry & Layer Sensitivity Profiling
Profiles all transformer layers comparing empirical activation covariance ($K_{\text{boundary}}$) against input-gradient Fisher information ($F_{\text{boundary}}$) across `o_proj` and `down_proj` modules:

```bash
python experiments/02_geometry_and_sensitivity_analysis.py
```

### 3. Multi-Model Dual-Use Unlearning Benchmark
Evaluates Unmodified Baseline, OBU Projected LoRA, and OBU Closed-Form Weight Surgery across all four models (`google/gemma-3-4b-it`, `Qwen/Qwen3.5-4B`, `HuggingFaceTB/SmolLM3-3B`, `ibm-granite/granite-4.2-3b`) and thresholds $\tau \in \{0.90, 0.95, 0.99\}$:

```bash
python experiments/03_adaptation_methods_comparison.py
```

### 4. In-Context Priming & Adversarial Relearning Stress Test
Evaluates 0/1/2/4-shot in-context priming robustness and 100-step fine-tuning relearning trajectories ($S_{50}$) across Baseline, OBU Projected LoRA, OBU Closed-Form Surgery, and Unconstrained LoRA:

```bash
python experiments/04_adversarial_and_relearning_stress_test.py \
    --model_ids "Qwen/Qwen3.5-4B" \
    --tau 0.95 \
    --relearn_steps 100
```

Both `03_adaptation_methods_comparison.py` and `04_adversarial_and_relearning_stress_test.py` support `--test` for a fast CPU smoke run.

---

## Running Unit Tests

```bash
pytest
```

---

## Citation

```bibtex
@article{ronchetti2026obu,
  title={Orthogonal Boundary Unlearning for Dual-Use Concepts in Large Language Models},
  author={Ronchetti, Niccol{\`o}},
  journal={arXiv preprint arXiv:2610.27490},
  year={2026},
  url={https://arxiv.org/abs/2610.27490}
}
```

---

## License

This project is licensed under the Apache 2.0 License.
