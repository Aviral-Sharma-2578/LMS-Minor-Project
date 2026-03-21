"""
blimp_analysis.py — BLiMP Performance as a Function of Sentence Properties
===========================================================================
Replicates the analysis from Warstadt et al. (2020, TACL) §5.3:
  1. Sentence length   (token count of acceptable sentence)
  2. Perplexity         (exp(mean surprisal) — length-independent)
  3. Log-probability    (total log P of acceptable sentence — length-sensitive)
  4. Model confidence   (|log P(S_good) − log P(S_bad)|)

Evaluates GPT-2 on sampled BLiMP pairs, bins results into quantiles,
and produces:
  • Console tables with per-bin accuracy
  • A 2×2 subplot chart  →  analysis.png
"""

import os
import random
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

from utils import (
    MODEL_ID,
    BLIMP_SUBSETS,
    compute_metrics,
    load_blimp_subset,
    load_model,
)

# ── Reproducibility ──────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

# ── Configuration ────────────────────────────────────────────────────────────
BLIMP_SAMPLES_PER_SUBSET = 200        # pairs per sub-dataset (↑ from 100 for bin stats)
NUM_BINS = 5                           # quantile bins per factor

# ── Load Model & Tokenizer ──────────────────────────────────────────────────
model, tokenizer = load_model()


# ═══════════════════════════════════════════════════════════════════════════════
#  COLLECT PER-PAIR RECORDS FROM BLiMP
# ═══════════════════════════════════════════════════════════════════════════════

def collect_blimp_records():
    """
    Evaluate sampled BLiMP pairs and return a list of per-pair dicts:
      {correct, sentence_length, perplexity, logprob_good, confidence, phenomenon}
    """
    print("=" * 70)
    print("  COLLECTING BLiMP PAIR-LEVEL DATA")
    print("=" * 70, "\n")

    records = []

    for entry in BLIMP_SUBSETS:
        subset_name = entry["filter"]
        phenomenon  = entry["phenomenon"]

        print(f"  Loading & evaluating: {subset_name} …", end=" ", flush=True)
        ds = load_blimp_subset(subset_name)

        n = min(BLIMP_SAMPLES_PER_SUBSET, len(ds))
        indices = random.sample(range(len(ds)), n)

        subset_correct = 0
        for idx in indices:
            row = ds[idx]
            g = compute_metrics(row["sentence_good"])
            b = compute_metrics(row["sentence_bad"])

            correct = g["total_logprob"] > b["total_logprob"]
            confidence = abs(g["total_logprob"] - b["total_logprob"])

            if correct:
                subset_correct += 1

            records.append({
                "correct": correct,
                "sentence_length": g["n_tokens"],
                "perplexity": g["perplexity"],
                "logprob_good": g["total_logprob"],
                "confidence": confidence,
                "phenomenon": phenomenon,
            })

        print(f"{subset_correct}/{n} correct ({subset_correct/n*100:.1f}%)")

    print(f"\n  Total pairs collected: {len(records)}\n")
    return records


# ═══════════════════════════════════════════════════════════════════════════════
#  BINNED ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

FACTORS = [
    ("sentence_length", "Sentence Length (tokens)"),
    ("perplexity",      "Perplexity"),
    ("logprob_good",    "Log P(acceptable)"),
    ("confidence",      "Model Confidence |Δ log P|"),
]


def _bin_by_unique_values(records, factor_key, min_count=15):
    """
    Group records by each unique value of `factor_key` (ideal for
    discrete / low-cardinality variables like sentence length).
    Returns the same (bin_edges, accuracies, counts) signature.
    Excludes bins with fewer than `min_count` samples to avoid
    high-variance spikes in the visualization.
    """
    values = np.array([r[factor_key] for r in records])
    corrects = np.array([r["correct"] for r in records])

    unique_vals = np.sort(np.unique(values))

    bin_edges = []
    accuracies = []
    counts = []

    for v in unique_vals:
        mask = values == v
        n = mask.sum()
        
        if n < min_count:
            continue
            
        acc = corrects[mask].mean() * 100 if n else 0.0

        bin_edges.append((v, v))
        accuracies.append(acc)
        counts.append(int(n))

    return bin_edges, accuracies, counts


# Factors whose values are discrete integers → group by unique value
DISCRETE_FACTORS = {"sentence_length"}


def compute_bin_accuracies(records, factor_key, num_bins=NUM_BINS):
    """
    Bin records by quantiles of `factor_key` and return:
      bin_edges  – list of (lo, hi) tuples
      accuracies – list of accuracy (%) per bin
      counts     – list of pair counts per bin

    For discrete factors (e.g. sentence_length) we group by each
    unique value instead of forcing percentile bins.
    """
    if factor_key in DISCRETE_FACTORS:
        return _bin_by_unique_values(records, factor_key)

    values = np.array([r[factor_key] for r in records])
    corrects = np.array([r["correct"] for r in records])

    # Quantile bin edges
    quantiles = np.linspace(0, 100, num_bins + 1)
    edges = np.percentile(values, quantiles)

    bin_edges = []
    accuracies = []
    counts = []

    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        if i < num_bins - 1:
            mask = (values >= lo) & (values < hi)
        else:
            mask = (values >= lo) & (values <= hi)

        n = mask.sum()
        if n == 0:
            acc = 0.0
        else:
            acc = corrects[mask].mean() * 100

        bin_edges.append((lo, hi))
        accuracies.append(acc)
        counts.append(int(n))

    return bin_edges, accuracies, counts



def analyse_by_factor(records):
    """Print per-factor binned accuracy tables to console."""
    print("=" * 70)
    print("  PART 3 — ACCURACY BY SENTENCE PROPERTIES")
    print("=" * 70, "\n")

    all_results = {}

    for factor_key, factor_label in FACTORS:
        bin_edges, accuracies, counts = compute_bin_accuracies(records, factor_key)

        print(f"  ── {factor_label} ──")
        print(f"  {'Bin':>5s}  {'Range':>24s}  {'N':>5s}  {'Accuracy':>8s}")
        print(f"  {'─'*5}  {'─'*24}  {'─'*5}  {'─'*8}")

        for i, ((lo, hi), acc, n) in enumerate(zip(bin_edges, accuracies, counts)):
            print(f"  {i+1:>5d}  {lo:>10.2f} – {hi:>10.2f}  {n:>5d}  {acc:>7.1f}%")

        overall = sum(1 for r in records if r["correct"]) / len(records) * 100
        print(f"  {'':>5s}  {'Overall':>24s}  {len(records):>5d}  {overall:>7.1f}%")
        print()

        all_results[factor_key] = {
            "label": factor_label,
            "bin_edges": bin_edges,
            "accuracies": accuracies,
            "counts": counts,
        }

    return all_results


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUALISATION — 2×2 SUBPLOT
# ═══════════════════════════════════════════════════════════════════════════════

def save_factor_plots(factor_results):
    """Save a 2×2 subplot chart of accuracy vs. each factor to analysis.png."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f"BLiMP Accuracy by Sentence Properties — {MODEL_ID}",
                 fontsize=14, fontweight="bold", y=0.98)

    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]

    for ax, (factor_key, _), color in zip(axes.flat, FACTORS, colors):
        res = factor_results[factor_key]
        bin_edges = res["bin_edges"]
        accuracies = res["accuracies"]
        counts = res["counts"]

        # X-axis: midpoint of each bin (for discrete bins lo==hi, so midpoint = lo)
        midpoints = [(lo + hi) / 2 for lo, hi in bin_edges]


        ax.plot(midpoints, accuracies, marker="o", color=color,
                linewidth=2, markersize=7, zorder=3)
        ax.fill_between(midpoints, accuracies, alpha=0.15, color=color)

        # Annotate counts
        for xp, yp, n in zip(midpoints, accuracies, counts):
            ax.annotate(f"n={n}", (xp, yp), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=7, color="gray")

        ax.set_xlabel(res["label"], fontsize=10)
        ax.set_ylabel("Accuracy (%)", fontsize=10)
        ax.set_ylim(40, 105)
        ax.axhline(y=50, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/analysis.png", dpi=150)
    print("Factor analysis chart saved to results/analysis.png")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  PER-PHENOMENON BREAKDOWN TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def print_phenomenon_summary(records):
    """Print per-phenomenon summary statistics."""
    print("=" * 70)
    print("  PER-PHENOMENON SUMMARY")
    print("=" * 70)
    print(f"  {'Phenomenon':<40s}  {'N':>5s}  {'Acc':>6s}  "
          f"{'Avg Len':>7s}  {'Avg PPL':>8s}  {'Avg Conf':>8s}")
    print(f"  {'─'*40}  {'─'*5}  {'─'*6}  {'─'*7}  {'─'*8}  {'─'*8}")

    by_phenom = defaultdict(list)
    for r in records:
        by_phenom[r["phenomenon"]].append(r)

    for phenom, recs in by_phenom.items():
        n = len(recs)
        acc = sum(1 for r in recs if r["correct"]) / n * 100
        avg_len = sum(r["sentence_length"] for r in recs) / n
        avg_ppl = sum(r["perplexity"] for r in recs) / n
        avg_conf = sum(r["confidence"] for r in recs) / n
        print(f"  {phenom:<40s}  {n:>5d}  {acc:>5.1f}%  "
              f"{avg_len:>7.1f}  {avg_ppl:>8.1f}  {avg_conf:>8.2f}")

    print("=" * 70, "\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Step 1: Collect pair-level data
    records = collect_blimp_records()

    # Step 2: Per-phenomenon summary
    print_phenomenon_summary(records)

    # Step 3: Binned accuracy analysis
    factor_results = analyse_by_factor(records)

    # Step 4: Save 2×2 plot
    save_factor_plots(factor_results)
