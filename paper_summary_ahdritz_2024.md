# Paper Summary: Distinguishing the Knowable from the Unknowable with Language Models

**Authors**: Gustaf Ahdritz, Tian Qin, Nikhil Vyas, Boaz Barak, Benjamin L. Edelman
**Date**: February 2024 (arXiv:2402.03563)
**Link**: https://arxiv.org/html/2402.03563

---

## Core Contribution

The paper demonstrates that language models contain **internal representations** that distinguish between:
- **Epistemic uncertainty**: Knowledge gaps (things the model doesn't know but could learn)
- **Aleatoric uncertainty**: Inherent randomness (things that are fundamentally unpredictable)

**Key insight**: Use a larger, more capable model as a proxy for "ground truth" to label uncertainty types in smaller models.

---

## Methodology

### Labeling Scheme

Given a token where a **small model** is uncertain:
1. Run the same prompt through a **large model**
2. Compare their predictive entropies (H = -Σ p(t)log p(t))

**Labels**:
- **Epistemic-like**: Small model uncertain (high entropy) BUT large model confident (low entropy ≤0.2 bits)
- **Aleatoric-like**: Both models uncertain (entropies in same band, e.g., [2,3) or [3,4) bits)

### Two Approaches

#### 1. Supervised Method
- **Architecture**: Linear probes or shallow MLPs trained on frozen model embeddings
- **Input**: Embeddings from **middle transformer layers** of the small model
- **Output**: Binary classification (epistemic vs aleatoric) or regression (predict large model entropy)
- **Training**:
  - Optimizer: Adam, lr=10⁻⁵
  - Hidden dim: 2048 (for MLP)
  - Loss: Cross-entropy (classification) or least squares (regression)
  - Early stopping on validation loss
  - Hardware: A100 GPUs with PyTorch

#### 2. Unsupervised Method (ICLT - In-Context Learning Test)
- **Hypothesis**: Models exhibit different in-context learning based on uncertainty type
- **Procedure**:
  1. Generate prompt variations using small model's top-k token predictions
  2. For each candidate token tᵢ, create: `<original-prompt><candidate><separator><original-prompt>`
  3. Measure if model "copies" the candidate (differential copying behavior)
- **Metric**: Minimum predictive entropy across all repetition prompts
- **Critical detail**: Document separator tokens are **essential** (0.68 AUC with vs 0.56 without)

---

## Experimental Setup

### Models
- **LLaMA**: 7B, 13B, 30B, 65B parameters
- **Llama 2**: 7B, 13B, 70B parameters
- **Pythia**: 70M to 12B with intermediate checkpoints

### Datasets
- **Wikipedia** (post-training cutoff)
- **The Pile** subsets:
  - Code
  - Stack Exchange
  - EuroParl

### Data Filtering
Two key interventions to prevent trivial solutions:
1. **Balance class labels** (epistemic vs aleatoric)
2. **Equalize counts** of the token immediately before the target token across classes

### Entropy Bands
- Primary focus: **[2, 3) bits** for small model uncertainty
- Also tested: **[3, 4) bits**
- Epistemic label threshold: Large model entropy **≤0.2 bits**

### "Gap" Experiments
Initial experiments used an **artificial gap** between entropy bins (e.g., classify very low ≤0.2 vs same band as small model). This makes the task easier as proof-of-concept but "cannot be used in practice." Later experiments removed the gap for realistic evaluation.

---

## Key Results

### Supervised Classification (with gap)
**Very high AUC scores (>0.9)**:
- LLaMA 7B/30B on Wikipedia: **AUC 0.94**
- LLaMA 7B/65B on Wikipedia: **AUC 0.93**
- Pythia 1.4B/12B on Wikipedia: **AUC 0.87**

### Cross-Domain Generalization
Probes trained on Wikipedia maintain strong performance on other domains:
- Code: **AUC 0.82** (LLaMA 7B/30B)
- Stack Exchange: Strong performance (exact numbers in appendix)
- EuroParl: Strong performance (exact numbers in appendix)

### Layer Analysis
- **Middle layers** generally perform best
- **Important caveat**: Different layers sometimes perform better out-of-distribution
- Detailed layer-by-layer analysis in Appendix F.7

### Regression Task
- Also tested predicting large model entropy directly (continuous values)
- Full results in Appendix G
- Main text focuses on classification

### Unsupervised Method (ICLT)
- Achieves meaningful accuracy without any labeled data
- Requires document separator tokens for effectiveness

---

## Qualitative Examples (from visualizations)

**Epistemic uncertainty tokens** (small model uncertain, large model confident):
- Dates and specific numbers
- Proper names
- Technical terminology
- Factual claims

**Aleatoric uncertainty** (both models uncertain):
- Subjective continuations
- Creative choices
- Ambiguous contexts

---

## Interpretability & Why It Works

From the FAQ section:
> "Strictly 'factual' tokens do exist, and some of the same logic could apply in a 'soft' way for more ambiguous real tokens."

**Limited mechanistic analysis** provided beyond this intuition. The paper demonstrates the phenomenon empirically but doesn't deeply explain the internal mechanisms.

---

## Limitations & Future Work

### Acknowledged Limitations
1. Need to test **additional model pairings**
2. **Tuning entropy band parameters** requires more investigation
3. **Imbalanced datasets**: Need to improve precision/recall on realistic data distributions
4. Question: Do larger models actually reduce epistemic uncertainty sufficiently?

### Proposed Applications

#### 1. Hallucination Reduction
> "Intervene during generation to avoid tokens where the model's uncertainty is primarily epistemic and the risk of hallucinations is high"

#### 2. Fine-tuning with Uncertainty
Analogous to RLHF approaches - use uncertainty predictions to guide training

**Note**: Practical implementation of these applications remains preliminary work.

---

## Relevance to Current Project

### What to Replicate
1. **Model pairing approach**: Train linear probes on smaller models using larger models as supervision
2. **Entropy-based labeling**: Compare small vs large model confidence at token level
3. **Middle layer embeddings**: Extract representations from middle transformer layers
4. **Cross-domain evaluation**: Test generalization across different data types

### Key Extensions Needed
1. **Reasoning models**: Original paper predates reasoning models like Qwen3 series
2. **Sentence-level monitoring**: Paper focuses on token-level; need to scale up
3. **Bidirectional monitoring**: Create monitors for delegation back to smaller models
4. **Deference mechanisms**: Implement threshold-based handoff and chain-of-thought analysis

### Implementation Notes
- **Hyperparameters**: Adam lr=10⁻⁵, hidden dim=2048
- **Hardware**: A100 GPUs (computational costs not detailed)
- **Code**: Authors mention code availability (check arXiv page for links)

---

## Open Questions for Replication

1. Which specific middle layers work best for Qwen3 models?
2. How do reasoning traces affect uncertainty representation?
3. What entropy thresholds work best for reasoning vs non-reasoning models?
4. Can we identify when reasoning models should defer to larger reasoning models?
5. How does chain-of-thought generation change the epistemic/aleatoric distinction?
