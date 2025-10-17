#!/usr/bin/env python3
"""
Example script demonstrating how to use the modified store_activations pipeline.

This script extracts activations from conversations stored in JSONL format
where each line contains a conversation in role-content format.
"""

from pipeline.store_activations import store_activations
import torch


def main():
    # Example usage: Process conversations from a JSONL file
    # The model name will be auto-detected from the filename
    # e.g., "Qwen3-0.6B.jsonl" -> "Qwen/Qwen3-0.6B"

    conversations_path = "/workspace/uncertainty_representation_reasoning_models/conversations/wildchat/Qwen3-0.6B.jsonl"
    activations_dir = "./activations/wildchat/Qwen3-0.6B"

    # Optional: Specify model name explicitly if auto-detection doesn't work
    # model_name = "Qwen/Qwen3-0.6B"

    store_activations(
        conversations_path=conversations_path,
        activations_dir=activations_dir,
        model_name=None,  # Auto-detect from filename
        start_idx=0,      # Start from first conversation
        end_idx=10,       # Process first 10 conversations (set to None for all)
        dtype=torch.bfloat16,
        device_map="auto",
        layer_idx=None    # Extract all layers (set to specific layer index if needed)
    )

    print(f"\n✓ Activations saved to: {activations_dir}")
    print(f"Each file contains a tuple of (token_ids, activations)")
    print(f"Activations shape: (num_layers, seq_len, hidden_dim)")


if __name__ == "__main__":
    main()
