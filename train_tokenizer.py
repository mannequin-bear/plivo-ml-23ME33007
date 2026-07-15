"""
Train a BPE tokenizer on a text file.
This script is slow and memory-intensive, but it is written in pure Python
and standard libraries, respecting the constraints of the assignment.

Example usage from the 'starter' directory:
python train_tokenizer.py --data ../data/train_corpus.txt --vocab_size 4096 --out bpe_tokenizer.model
"""
import argparse
import json
from collections import defaultdict


def get_stats(ids):
    """Counts the frequency of adjacent pairs of tokens."""
    counts = defaultdict(int)
    for pair in zip(ids, ids[1:]):
        counts[pair] += 1
    return counts


def merge(ids, pair, idx):
    """Replaces all occurrences of a pair with a new token index."""
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            new_ids.append(idx)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


def main():
    parser = argparse.ArgumentParser(
        description="Train a BPE tokenizer from a text corpus."
    )
    parser.add_argument(
        "--data", required=True, help="Path to the training corpus (.txt file)."
    )
    parser.add_argument(
        "--vocab_size", type=int, default=4096, help="Desired vocabulary size."
    )
    parser.add_argument(
        "--out",
        default="bpe_tokenizer.model",
        help="Path to save the trained tokenizer model.",
    )
    args = parser.parse_args()

    if args.vocab_size < 256:
        raise ValueError("Vocabulary size must be at least 256.")

    print("Loading and encoding corpus...")
    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()
    tokens = list(text.encode("utf-8"))

    num_merges = args.vocab_size - 256
    merges = []  # List of (int, int) tuples, in order of merging

    print(f"Training for {num_merges} merges...")
    for i in range(num_merges):
        stats = get_stats(tokens)
        if not stats:
            print("No more pairs to merge. Stopping early.")
            break

        top_pair = max(stats, key=stats.get)
        new_token_id = 256 + i
        print(f"Merge {i + 1}/{num_merges}: {top_pair} -> {new_token_id} (count: {stats[top_pair]})")
        tokens = merge(tokens, top_pair, new_token_id)
        merges.append(top_pair)

    print(f"\nTraining complete. Final vocab size: {256 + len(merges)}")
    model = {"type": "bpe", "merges": [list(p) for p in merges]}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(model, f, indent=2)
    print(f"BPE tokenizer model saved to {args.out}")

if __name__ == "__main__":
    main()