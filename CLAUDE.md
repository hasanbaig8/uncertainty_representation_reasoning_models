# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research project on **uncertainty representation in reasoning models** with the goal of enabling "targeted reasoning deference to a larger LLM." The project replicates and extends findings from Ahdritz et al. (2024) - "Distinguishing the Knowable from the Unknowable with Language Models" (arXiv:2402.03563) - to reasoning models in the Qwen3 series.

### Core Research Questions
1. Can we build token-level monitors to distinguish epistemic (knowledge gap) vs aleatoric (inherent randomness) uncertainty in reasoning models?
2. Can we scale this monitoring from token-level to sentence-level?
3. When should a smaller reasoning model defer to a larger one, and vice versa?

## Environment Setup

**Python Environment**: This project uses a virtual environment in `venv/`
```bash
# Activate the environment
source venv/bin/activate

# Install/update dependencies
pip install -r requirements.txt
```

**Key Dependencies**:
- PyTorch 2.8.0 with CUDA 12 support
- Transformers 4.57.1 (HuggingFace)
- vLLM 0.11.0 (for efficient LLM inference)
- Ray 2.50.0 (for distributed computing)
- Polars 1.34.0 (for data processing)

## Project Documentation

### Essential Reading
1. **`paper_summary_ahdritz_2024.md`**: Comprehensive summary of the base paper including methodology, experimental setup, and key results. READ THIS FIRST before implementing uncertainty monitoring.

2. **Live Project Doc**: https://docs.google.com/document/d/1EHgItoFNJse0NhN8cu0H7HM4PKh_TVQ8_ajh2rdSMlE/export?format=md
   - Contains live updated project progress and implementation details

## Research Implementation Phases

### Phase 1: Replication (Base Paper)
- Replicate Ahdritz et al. findings on Qwen3 model series
- Train linear probes on frozen model embeddings
- Use larger models as "ground truth" proxy for uncertainty labels
- Focus on token-level classification: epistemic vs aleatoric uncertainty

**Key Implementation Details from Base Paper**:
- Extract embeddings from **middle transformer layers** (optimal performance)
- Use Adam optimizer with learning rate 10⁻⁵
- Hidden dimension: 2048 for MLP probes
- Entropy thresholds: Epistemic when large model entropy ≤0.2 bits, small model entropy in [2,3) or [3,4) bits
- Balance class labels and equalize preceding token counts to prevent trivial correlations

### Phase 2: Token-Level Monitoring
- Build uncertainty monitors that improve on entropy baselines
- Compare supervised (linear probes) vs unsupervised (ICLT) approaches
- Evaluate cross-domain generalization (Wikipedia → Code, Stack Exchange, EuroParl)

### Phase 3: Sentence-Level Scaling
- Extend token-level monitors to sentence-level granularity
- Create bidirectional monitors: small→large and large→small model delegation

### Phase 4: Deference Strategy
1. **Threshold-based handoff**: Simple trigger mechanisms
2. **Chain-of-thought analysis**: Examine reasoning chains during deferral
3. **Probabilistic measurement**: Log probability analysis and resampling

## Model Architecture Notes

### Uncertainty Labeling Scheme (from base paper)
For a token where a **small model** is uncertain:
- Run the same prompt through a **large model**
- Compare predictive entropies: H = -Σ p(t)log p(t)
- **Epistemic**: Small model uncertain BUT large model confident
- **Aleatoric**: Both models uncertain (entropies in same band)

### Reasoning Model Extensions
The base paper predates reasoning models. Key questions to investigate:
- How do reasoning traces affect uncertainty representation?
- Which layers in reasoning models encode uncertainty best?
- How does chain-of-thought generation change epistemic/aleatoric distinction?
- What entropy thresholds work for reasoning vs non-reasoning models?

## Hardware Requirements

- **GPU**: CUDA 12.x compatible (project includes cupy-cuda12x, nvidia-* packages)
- **Compute**: Ray distributed computing configured for multi-node training
- **Storage**: Space for model weights (Qwen3 series), embeddings, and datasets

## Development Notes

### Working with vLLM
The project includes vLLM for efficient LLM inference. This enables:
- Fast batch processing for uncertainty estimation
- Efficient serving of multiple model sizes simultaneously
- Memory-optimized attention mechanisms

### Data Processing
- **Polars** is used for fast dataframe operations (preferred over pandas)
- Expected datasets: Wikipedia, The Pile (Code, Stack Exchange, EuroParl subsets)

### Experiment Tracking
This is a research codebase. When implementing:
- Log hyperparameters and results systematically
- Save probe weights and embeddings for reproducibility
- Document any deviations from the base paper methodology
