#!/usr/bin/env python3
"""
Download only English rows from the WildChat-1M dataset.

This script filters the WildChat-1M dataset to include only English conversations
and saves them to a local file for efficient processing.
"""

import argparse
from datasets import load_dataset
import polars as pl
from pathlib import Path


def download_english_wildchat(output_path: str = "wildchat_english.parquet",
                               streaming: bool = True,
                               max_rows: int = None):
    """
    Download and filter WildChat-1M dataset for English rows only.

    Args:
        output_path: Path to save the filtered dataset
        streaming: Whether to use streaming mode (more memory efficient)
        max_rows: Maximum number of rows to download (None for all)
    """
    print("Loading WildChat-1M dataset...")

    if streaming:
        # Stream the dataset for memory efficiency
        dataset = load_dataset(
            "allenai/WildChat-1M",
            split="train",
            streaming=True
        )

        # Filter for English only
        print("Filtering for English conversations...")
        english_dataset = dataset.filter(lambda x: x.get('language') == 'English')

        # Collect rows
        english_rows = []
        for i, row in enumerate(english_dataset):
            if max_rows and i >= max_rows:
                break
            english_rows.append(row)
            if (i + 1) % 1000 == 0:
                print(f"Processed {i + 1} English rows...")

        print(f"Collected {len(english_rows)} English rows")

        # Convert to Polars DataFrame
        df = pl.DataFrame(english_rows)

    else:
        # Load full dataset into memory (faster but requires more RAM)
        dataset = load_dataset("allenai/WildChat-1M", split="train")

        print("Filtering for English conversations...")
        english_dataset = dataset.filter(lambda x: x.get('language') == 'English')

        if max_rows:
            english_dataset = english_dataset.select(range(min(max_rows, len(english_dataset))))

        print(f"Found {len(english_dataset)} English rows")

        # Convert to Polars DataFrame
        df = pl.DataFrame(english_dataset.to_dict())

    # Save to parquet
    output_file = Path(output_path)
    print(f"Saving to {output_file}...")
    df.write_parquet(output_file)

    print(f"✓ Successfully saved {len(df)} English rows to {output_file}")
    print(f"File size: {output_file.stat().st_size / (1024**2):.2f} MB")

    # Display summary statistics
    print("\nDataset summary:")
    print(f"  Total rows: {len(df)}")
    print(f"  Columns: {df.columns}")
    print(f"  Shape: {df.shape}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Download English rows from WildChat-1M dataset"
    )
    parser.add_argument(
        "-o", "--output",
        default="wildchat_english.parquet",
        help="Output file path (default: wildchat_english.parquet)"
    )
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="Disable streaming mode (loads full dataset into memory)"
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Maximum number of English rows to download (default: all)"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Preview the first few rows after downloading"
    )

    args = parser.parse_args()

    df = download_english_wildchat(
        output_path=args.output,
        streaming=not args.no_streaming,
        max_rows=args.max_rows
    )

    if args.preview:
        print("\nFirst 3 rows preview:")
        print(df.head(3))


if __name__ == "__main__":
    main()
