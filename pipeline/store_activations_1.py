'''
Stage 2: Store activations
'''
import nnsight
import torch
import json
import os
import gc
import logging
from typing import List, Dict, Optional, Any
from pathlib import Path
from pydantic import ValidationError
from transformers import AutoTokenizer, PreTrainedTokenizer

from pipeline.types import RolloutResponse, ChatMessage, FormattedResponse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_conversations_from_jsonl(jsonl_path: str) -> List[List[ChatMessage]]:
    """
    Load conversations from JSONL file where each line is a list of chat messages.

    Args:
        jsonl_path: Path to JSONL file containing conversations

    Returns:
        List of conversations, where each conversation is a list of ChatMessage dicts

    Raises:
        FileNotFoundError: If jsonl_path doesn't exist
        ValueError: If conversation data is invalid
    """
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Conversations file not found: {jsonl_path}")

    logger.info(f"Loading conversations from: {jsonl_path}")
    conversations = []

    with open(jsonl_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                conversation = json.loads(line)
                if not isinstance(conversation, list):
                    raise ValueError(f"Line {line_num}: Expected list of messages, got {type(conversation)}")

                # Validate that each message has 'role' and 'content'
                for msg_idx, msg in enumerate(conversation):
                    if not isinstance(msg, dict):
                        raise ValueError(f"Line {line_num}, message {msg_idx}: Expected dict, got {type(msg)}")
                    if 'role' not in msg or 'content' not in msg:
                        raise ValueError(f"Line {line_num}, message {msg_idx}: Missing 'role' or 'content'")

                conversations.append(conversation)

            except json.JSONDecodeError as e:
                logger.error(f"Line {line_num}: Invalid JSON - {e}")
                raise ValueError(f"JSON parsing failed on line {line_num}: {e}") from e

    if not conversations:
        raise ValueError(f"No conversations found in {jsonl_path}")

    logger.info(f"Loaded {len(conversations)} conversations")
    return conversations


def extract_model_name_from_path(file_path: str) -> str:
    """
    Extract model name from file path.

    Example: /path/to/conversations/wildchat/Qwen3-0.6B.jsonl -> Qwen/Qwen3-0.6B

    Args:
        file_path: Path to the JSONL file

    Returns:
        Model name in HuggingFace format (e.g., "Qwen/Qwen3-0.6B")
    """
    filename = Path(file_path).stem  # Gets "Qwen3-0.6B" from "Qwen3-0.6B.jsonl"

    # Map filename patterns to HuggingFace model names
    if filename.startswith("Qwen3-"):
        return f"Qwen/{filename}"
    elif filename.startswith("Qwen2.5-"):
        return f"Qwen/{filename}"
    elif filename.startswith("Qwen2-"):
        return f"Qwen/{filename}"
    else:
        # Generic fallback - assume format is already correct or needs manual specification
        logger.warning(f"Could not auto-detect model prefix for '{filename}'. Using as-is.")
        return filename


def format_conversations_with_chat_template(
    conversations: List[List[ChatMessage]],
    tokenizer: PreTrainedTokenizer
) -> List[str]:
    """
    Format conversations with chat template.

    Args:
        conversations: List of conversations (each conversation is a list of ChatMessage dicts)
        tokenizer: Tokenizer to use for chat template formatting

    Returns:
        List of formatted conversation strings with chat template applied
    """
    formatted_conversations: List[str] = []

    for conv_idx, conversation in enumerate(conversations):
        try:
            chat_formatted_result = tokenizer.apply_chat_template(
                conversation,  # type: ignore[arg-type]
                tokenize=False,
                add_generation_prompt=False
            )

            if not isinstance(chat_formatted_result, str):
                raise TypeError(f"Expected string from apply_chat_template, got {type(chat_formatted_result)}")

            formatted_conversations.append(chat_formatted_result)

        except Exception as e:
            logger.error(f"Error formatting conversation {conv_idx}: {e}")
            raise

    logger.info(f"Formatted {len(formatted_conversations)} conversations with chat template")
    return formatted_conversations

import threading
import queue
from concurrent.futures import ThreadPoolExecutor


def _save_activations_worker(save_queue: queue.Queue) -> None:
    """Worker function to save activations from queue to disk."""
    while True:
        item = save_queue.get()
        if item is None:  # Sentinel to stop worker
            break
        
        save_path, token_ids, activations = item
        try:
            # Save as tuple of (token_ids, activations)
            torch.save((token_ids, activations), save_path)
            logger.info(f"Saved activations to {save_path}")
        except Exception as e:
            logger.error(f"Error saving activations to {save_path}: {e}")
        finally:
            save_queue.task_done()


def store_activations(
    conversations_path: str,
    activations_dir: str = './activations',
    model_name: Optional[str] = None,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str = "auto",
    layer_idx: Optional[int] = None
) -> None:
    """
    Extract and store activations from conversations in JSONL format.

    Args:
        conversations_path: Path to JSONL file containing conversations in role-content format
        activations_dir: Directory to save activation tensors (defaults to './activations')
        model_name: HuggingFace model identifier (e.g., "Qwen/Qwen3-0.6B").
                    If None, will be auto-detected from filename.
        start_idx: Starting index for processing conversations (defaults to 0)
        end_idx: Ending index for processing conversations (defaults to None, processes all)
        dtype: Data type for model (defaults to torch.bfloat16)
        device_map: Device mapping strategy (defaults to "auto")
        layer_idx: Specific layer index to extract activations from (defaults to None, extracts all layers)

    Raises:
        FileNotFoundError: If conversations_path doesn't exist
        ValueError: If conversation data is invalid
    """
    # Auto-detect model name from path if not provided
    if model_name is None:
        model_name = extract_model_name_from_path(conversations_path)
        logger.info(f"Auto-detected model name: {model_name}")

    # Load conversations from JSONL
    conversations = load_conversations_from_jsonl(conversations_path)

    # Load tokenizer
    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Format conversations with chat template
    formatted_conversations = format_conversations_with_chat_template(conversations, tokenizer)

    # Create activations directory
    os.makedirs(activations_dir, exist_ok=True)
    logger.info(f"Activations will be saved to: {activations_dir}")

    # Load model with nnsight
    logger.info(f"Loading model: {model_name}")
    model = nnsight.LanguageModel(model_name, device_map=device_map, dtype=dtype)

    # Determine range to process
    end_idx = end_idx if end_idx is not None else len(formatted_conversations)
    conversations_to_process = formatted_conversations[start_idx:end_idx]

    logger.info(f"Processing {len(conversations_to_process)} conversations (indices {start_idx} to {end_idx})")

    # Create queue for saving activations and start worker thread
    save_queue: queue.Queue = queue.Queue(maxsize=10)  # Limit queue size to prevent excessive memory usage
    save_thread = threading.Thread(target=_save_activations_worker, args=(save_queue,))
    save_thread.start()

    try:
        # Process one at a time (simple and reliable)
        with torch.no_grad():
            for i, chat_formatted in enumerate(conversations_to_process):
                actual_idx = start_idx + i

                # Clear GPU memory
                gc.collect()
                torch.cuda.empty_cache()

                try:
                    # Tokenize to get token IDs (do this first, outside trace)
                    token_ids = tokenizer.encode(chat_formatted, return_tensors='pt')[0]

                    # Extract activations using nnsight trace
                    with model.trace(chat_formatted):
                        layer_outputs = []

                        if layer_idx is not None:
                            # Extract single layer
                            num_layers = len(model.model.layers)  # type: ignore[attr-defined]
                            if layer_idx >= num_layers or layer_idx < 0:
                                raise ValueError(f"layer_idx {layer_idx} is out of range. Model has {num_layers} layers (0-{num_layers-1})")
                            layer_outputs.append(model.model.layers[layer_idx].output[0])  # type: ignore[attr-defined]
                        else:
                            # Extract all layers
                            for layer in model.model.layers:  # type: ignore[attr-defined]
                                layer_outputs.append(layer.output[0])

                        # Stack: (num_layers, seq, d_model)
                        activations = torch.stack(layer_outputs, dim=0)

                        # Move to CPU and add to save queue
                        token_ids_cpu = token_ids.cpu()
                        activations_cpu = activations.cpu()
                        save_path = Path(activations_dir) / f"{actual_idx}.pt"

                        # Put in queue for background saving as tuple (token_ids, activations)
                        save_queue.put((save_path, token_ids_cpu, activations_cpu))
                        logger.info(f"Queued activations for conversation {actual_idx}")

                except Exception as e:
                    logger.error(f"Error on conversation {actual_idx}: {e}")
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue

        # Wait for all saves to complete
        save_queue.join()
        logger.info("All activations processed and queued for saving")

    finally:
        # Stop the save worker thread
        save_queue.put(None)  # Sentinel to stop worker
        save_thread.join()

    logger.info("Activation storage complete!")
