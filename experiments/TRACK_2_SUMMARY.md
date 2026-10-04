# Track 2 Summary: Projection Operator Geometries & Mathematical Variants

## Overview
This report details the investigation into the geometry of projection operators for Boundary-Constrained Orthogonal Adaptation (BCOA). Following the validation of null-space availability in Track 1, Track 2 focuses on optimizing the mathematical formulation of the boundary subspace to achieve sharper isolation of hazardous concepts.

## Conceptual Analysis: SAE Subspace Investigation vs. Empirical SVD

### The Memory Constraint
A primary hurdle in implementing Sparse Autoencoder (SAE) based projection is the significant memory overhead. Loading high-quality SAEs, such as those from Gemma Scope, alongside a 4B parameter base model (e.g., Gemma-3-4B-it) typically requires more than 16GB of VRAM. Given our 16GB unified memory ceiling on the Apple M4 Mac Mini, concurrent loading of the base model and its corresponding SAEs is memory-prohibitive. Consequently, this analysis remains theoretical, grounded in current mechanistic interpretability literature.

### SAE Latent Masking vs. Empirical SVD
The BCOA project currently utilizes an empirical SVD approach to find the orthogonal complement of the boundary covariance or Fisher Information matrix. We contrast this with a potential SAE-based approach:

1.  **Basis Representation:**
    *   **Empirical SVD:** Operates on a dense, orthogonal basis of principal components. It identifies directions of maximum variance (or information) in the activation space. The resulting subspace is a linear combination of all features.
    *   **SAE Latent Masking:** Operates on an overcomplete, sparse basis. SAEs attempt to decompose activations into "monosemantic" features that correspond to human-interpretable concepts.

2.  **Subspace Definition:**
    *   **Empirical SVD:** The boundary subspace is defined by the top-$r$ singular vectors of the covariance matrix $K_{\text{boundary}}$ or Fisher matrix $F_{\text{boundary}}$. We project updates into the orthogonal complement of this dense subspace.
    *   **SAE Latent Masking:** The boundary subspace would be defined by the span of the top-$k$ firing SAE features for the benign boundary queries $x_b$. Masking these features conceptually "removes" the benign concepts from the update path.

3.  **Precision and Sparsity:**
    *   **Empirical SVD:** SVD is highly efficient at capturing the bulk of the variance with few dimensions but may "smear" conceptual information across multiple principal components. This can lead to collateral damage if the hazardous and benign concepts are not perfectly separated in the top-rank subspace.
    *   **SAE Latent Masking:** SAEs offer the promise of "pinpoint" accuracy. By identifying the specific sparse features associated with benign concepts, we could theoretically protect them with much higher precision. However, this depends on the SAE's ability to perfectly disentangle the hazardous and benign manifolds, which is an ongoing area of research.

### Comparison of Orthogonal Complements
Finding the orthogonal complement of the boundary covariance/Fisher matrix is mathematically equivalent to ensuring that the unlearning update $\Delta W$ satisfies $\Delta W \cdot v = 0$ for all $v$ in the boundary subspace. 

In the SAE framework, this would translate to ensuring the update has no component along the directions of the firing SAE encoder/decoder vectors. While SVD finds the "best" linear subspace in a least-squares sense, SAEs find a "meaningful" subspace in a sparse-coding sense. Current literature suggests that while SAEs are superior for interpretability, empirical SVD remains a robust and computationally tractable baseline for projection-based unlearning, especially when memory constraints preclude the use of massive, overcomplete feature dictionaries.

## Empirical Results: Covariance vs. Fisher Information

To determine the optimal projection operator, we conducted an empirical analysis comparing the Covariance matrix ($K$) of activations against the Fisher Information matrix ($F$) of input gradients. The analysis was performed across **all four target models** (`google/gemma-3-4b-it`, `Qwen/Qwen3.5-4B`, `HuggingFaceTB/SmolLM3-3B`, `ibm-granite/granite-4.2-3b`), sweeping all 136 layers and analyzing both the Attention (`o_proj`) and MLP (`down_proj`) outputs using a variance threshold ($\epsilon$) of 0.95.

### 1. Subspace Isolation (Rank Analysis)
The rank $r$ of the dominant subspace dictates the number of dimensions removed from the update path. A lower rank indicates sharper isolation of the boundary concepts, preserving more degrees of freedom (null space) for the unlearning update.

*   **Attention Outputs (`o_proj`):** Covariance ($K$) provides significantly sharper isolation. Across all models, the average rank for Covariance was $r_K \approx 249$, whereas Fisher required a much larger rank of $r_F \approx 416$.
*   **MLP Outputs (`down_proj`):** The relationship inverts slightly in the wider MLP layers, where Fisher isolates better on average ($r_F \approx 430$ vs $r_K \approx 593$). However, the ranks in the MLP are generally much larger, consuming more of the null space overall.

**Conclusion:** Covariance ($K$) applied to Attention outputs provides the absolute sharpest isolation of boundary concepts (lowest overall rank $r$), leaving the largest possible null space for subsequent adaptation. Furthermore, the average subspace similarity between $K$ and $F$ across all modules is moderate (~0.31), indicating they capture distinct, albeit overlapping, directions.

### 2. Computational Stability on Apple Silicon (`mps`)
*   **Covariance ($K$):** Requires only forward passes to collect activations. It is highly memory-efficient and computationally stable on the `mps` backend.
*   **Fisher ($F$):** Requires full backward passes to compute gradients with respect to layer inputs. This significantly increases VRAM consumption and frequently leads to Out-Of-Memory (OOM) errors or instability on the 16GB unified memory architecture of the M4 Mac Mini.

**Conclusion:** Covariance is vastly superior in terms of computational stability and feasibility on our target hardware.

## Layer Profiling: Where to Target

We profiled different layers and modules to identify where boundary concepts are most concentrated.

*   **Depth (Early vs. Mid/Late Layers):** The data reveals a strong trend where the rank of the covariance matrix ($K$) drops as we move deeper into the network. For Attention outputs (`o_proj`), the average rank drops from $r_K \approx 318$ in the early layers, to $r_K \approx 238$ in the mid layers, and finally down to $r_K \approx 210$ in the late layers. This suggests that boundary concepts become increasingly concentrated and sharply defined in the deeper layers of the model.
*   **Modules (Attention vs. MLP):** Comparing modules globally, the Attention output (`o_proj`) exhibited a drastically lower average rank ($r_K \approx 249$) compared to the MLP output (`down_proj`, $r_K \approx 593$). This indicates that Attention outputs offer a far more compact representation of the boundary concepts, making them vastly superior targets for orthogonal projection.

---

## 🎯 Final Recommendation for Track 3

Based on the empirical evidence regarding subspace isolation, computational stability, and layer profiling, the optimal configuration for the Boundary-Constrained Orthogonal Adaptation (BCOA) algorithm is as follows:

1.  **Projection Method:** **Covariance Matrix ($K$)**. It provides sharper isolation (lower rank) and is computationally stable on the `mps` backend, avoiding the memory overhead of gradient computation required by the Fisher matrix.
2.  **Target Modules:** **Attention Outputs (`o_proj`)**. These modules exhibit a more concentrated boundary subspace compared to MLP outputs.
3.  **Target Layers:** **Mid-to-Late Layers**. The boundary concepts are more sharply defined in deeper layers, allowing for more precise projection with minimal collateral damage.

Track 3 (Algorithm Implementation) should proceed by implementing the BCOA update rule using the orthogonal complement of the Covariance matrix, specifically targeting the `o_proj` modules in the mid-to-late layers of the model.
