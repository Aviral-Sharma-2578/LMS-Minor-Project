"""
custom_data_analysis.py — GPT-2 Evaluation on Custom Hand-Crafted Data
=======================================================================
Evaluates GPT-2 on minimal pairs from three linguistic phenomena:
  1. Subject-Verb Agreement  (8 sub-phenomena, 50 pairs each)
  2. Reflexive Binding        (3 sub-phenomena, 50 pairs each)
  3. Negative Polarity Items  (2 sub-phenomena, 50 pairs each)

Metrics per pair:
  • Mean surprisal (good & bad sentence)
  • Total log-probability
  • Perplexity
  • Probability ratio  P(good) / P(bad)
  • Model confidence   |Δ log P|
  • Force-choice accuracy  (log P(good) > log P(bad))

Outputs:
  • Console: per-sub-phenomenon tables + phenomenon-level aggregate
  • Chart:   results/custom_data_results.png
"""

import csv
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from utils import compute_metrics, load_model, probability_ratio, MODEL_ID

# ── Load Model & Tokenizer ──────────────────────────────────────────────────
model, tokenizer = load_model()

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

# Phenomena folders to process (ignoring blimp)
PHENOMENA_FOLDERS = [
    "Subject-Verb Agreement",
    "Reflexive Binding",
    "NPI",
]


# ═════════════════════════════════════════════════════════════════════════════
#  CSV LOADING & SENTENCE CONSTRUCTION
# ═════════════════════════════════════════════════════════════════════════════

def load_pairs_from_csv(csv_path):
    """
    Load minimal pairs from a CSV file.

    Handles two CSV formats:
      • NPI format:  Grammatical_Prefix, Ungrammatical_Prefix, NPI
          → good = "{Gram_Prefix} {NPI} …"
          → bad  = "{Ungram_Prefix} {NPI} …"
      • SVA / Reflexive format:  Subject, Correct_Verb, Incorrect_Verb
          → good = "{Subject} {Correct_Verb}."
          → bad  = "{Subject} {Incorrect_Verb}."

    Returns list of (good_sentence, bad_sentence) tuples.
    """
    pairs = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames

        is_npi = "Grammatical_Prefix" in headers

        for row in reader:
            if is_npi:
                gram_prefix = row["Grammatical_Prefix"].strip()
                ungram_prefix = row["Ungrammatical_Prefix"].strip()
                npi = row["NPI"].strip()
                good = f"{gram_prefix} {npi}."
                bad = f"{ungram_prefix} {npi}."
            else:
                subject = row["Subject"].strip()
                correct = row["Correct_Verb"].strip()
                incorrect = row["Incorrect_Verb"].strip()
                good = f"{subject} {correct}."
                bad = f"{subject} {incorrect}."

            pairs.append((good, bad))

    return pairs


# ═════════════════════════════════════════════════════════════════════════════
#  EVALUATION
# ═════════════════════════════════════════════════════════════════════════════

def evaluate_pairs(pairs):
    """
    Evaluate a list of (good, bad) sentence pairs with GPT-2.

    Returns a list of per-pair result dicts.
    """
    results = []
    for good_sent, bad_sent in pairs:
        g = compute_metrics(good_sent, model, tokenizer)
        b = compute_metrics(bad_sent, model, tokenizer)

        correct = g["total_logprob"] > b["total_logprob"]
        confidence = abs(g["total_logprob"] - b["total_logprob"])
        ratio = probability_ratio(g["total_logprob"], b["total_logprob"])

        results.append({
            "good_sentence": good_sent,
            "bad_sentence": bad_sent,
            "correct": correct,
            "good_surprisal": g["mean_surprisal"],
            "bad_surprisal": b["mean_surprisal"],
            "good_logprob": g["total_logprob"],
            "bad_logprob": b["total_logprob"],
            "good_perplexity": g["perplexity"],
            "bad_perplexity": b["perplexity"],
            "confidence": confidence,
            "prob_ratio": ratio,
            "n_tokens": g["n_tokens"],
        })

    return results


def aggregate_results(results):
    """Compute aggregate metrics from a list of per-pair result dicts."""
    n = len(results)
    if n == 0:
        return {}

    n_correct = sum(1 for r in results if r["correct"])
    acc = n_correct / n * 100
    avg_good_surp = sum(r["good_surprisal"] for r in results) / n
    avg_bad_surp = sum(r["bad_surprisal"] for r in results) / n
    avg_good_logp = sum(r["good_logprob"] for r in results) / n
    avg_bad_logp = sum(r["bad_logprob"] for r in results) / n
    avg_good_ppl = sum(r["good_perplexity"] for r in results) / n
    avg_bad_ppl = sum(r["bad_perplexity"] for r in results) / n
    avg_confidence = sum(r["confidence"] for r in results) / n
    avg_ratio = sum(r["prob_ratio"] for r in results) / n

    return {
        "n": n,
        "n_correct": n_correct,
        "accuracy": acc,
        "avg_good_surprisal": avg_good_surp,
        "avg_bad_surprisal": avg_bad_surp,
        "avg_good_logprob": avg_good_logp,
        "avg_bad_logprob": avg_bad_logp,
        "avg_good_perplexity": avg_good_ppl,
        "avg_bad_perplexity": avg_bad_ppl,
        "avg_confidence": avg_confidence,
        "avg_prob_ratio": avg_ratio,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN EVALUATION LOOP
# ═════════════════════════════════════════════════════════════════════════════

def run_evaluation():
    """
    Iterate over all phenomena folders, load CSVs, evaluate, and collect
    results organized by phenomenon → sub-phenomenon.
    """
    # { phenomenon_name: { sub_phenomenon_name: aggregated_dict } }
    all_results = {}

    for folder in PHENOMENA_FOLDERS:
        folder_path = os.path.join(DATA_DIR, folder)
        if not os.path.isdir(folder_path):
            print(f"  ⚠ Folder not found: {folder_path}")
            continue

        print(f"\n{'═' * 70}")
        print(f"  PHENOMENON: {folder}")
        print(f"{'═' * 70}\n")

        phenomenon_results = {}
        csv_files = sorted(f for f in os.listdir(folder_path) if f.endswith(".csv"))

        for csv_file in csv_files:
            csv_path = os.path.join(folder_path, csv_file)
            sub_name = csv_file.replace(".csv", "").replace("_", " ").title()

            print(f"  ── {sub_name} ({csv_file}) ──")

            pairs = load_pairs_from_csv(csv_path)
            results = evaluate_pairs(pairs)
            agg = aggregate_results(results)

            print(f"    Pairs evaluated : {agg['n']}")
            print(f"    Accuracy        : {agg['accuracy']:.1f}%")
            print(f"    Avg surprisal   : good {agg['avg_good_surprisal']:.4f}  |  bad {agg['avg_bad_surprisal']:.4f}")
            print(f"    Avg log P       : good {agg['avg_good_logprob']:.4f}  |  bad {agg['avg_bad_logprob']:.4f}")
            print(f"    Avg perplexity  : good {agg['avg_good_perplexity']:.2f}  |  bad {agg['avg_bad_perplexity']:.2f}")
            print(f"    Avg confidence  : {agg['avg_confidence']:.4f}")
            print(f"    Avg P(g)/P(b)   : {agg['avg_prob_ratio']:.4f}")
            print()

            phenomenon_results[sub_name] = agg

        all_results[folder] = phenomenon_results

    return all_results


# ═════════════════════════════════════════════════════════════════════════════
#  SUMMARY TABLE
# ═════════════════════════════════════════════════════════════════════════════

def print_summary_table(all_results):
    """Print a comprehensive summary table across all phenomena."""
    print(f"\n{'═' * 110}")
    print(f"  COMPREHENSIVE SUMMARY — {MODEL_ID}")
    print(f"{'═' * 110}")

    header = (
        f"  {'Phenomenon':<30s}  {'Sub-Phenomenon':<35s}  "
        f"{'N':>4s}  {'Acc':>6s}  {'Surp(G)':>8s}  {'Surp(B)':>8s}  "
        f"{'Conf':>7s}  {'P-Ratio':>8s}"
    )
    print(header)
    sep = f"  {'─' * 30}  {'─' * 35}  {'─' * 4}  {'─' * 6}  {'─' * 8}  {'─' * 8}  {'─' * 7}  {'─' * 8}"
    print(sep)

    # Per-phenomenon totals
    for phenomenon, subs in all_results.items():
        first = True
        phenom_n = 0
        phenom_correct = 0

        for sub_name, agg in subs.items():
            phenom_label = phenomenon if first else ""
            first = False

            phenom_n += agg["n"]
            phenom_correct += agg["n_correct"]

            print(
                f"  {phenom_label:<30s}  {sub_name:<35s}  "
                f"{agg['n']:>4d}  {agg['accuracy']:>5.1f}%  "
                f"{agg['avg_good_surprisal']:>8.4f}  {agg['avg_bad_surprisal']:>8.4f}  "
                f"{agg['avg_confidence']:>7.4f}  {agg['avg_prob_ratio']:>8.4f}"
            )

        # Phenomenon total
        if phenom_n > 0:
            phenom_acc = phenom_correct / phenom_n * 100
            print(
                f"  {'':>30s}  {'── TOTAL ──':<35s}  "
                f"{phenom_n:>4d}  {phenom_acc:>5.1f}%  "
                f"{'':>8s}  {'':>8s}  {'':>7s}  {'':>8s}"
            )
        print()

    # Grand total
    total_n = sum(agg["n"] for subs in all_results.values() for agg in subs.values())
    total_correct = sum(
        agg["n_correct"]
        for subs in all_results.values()
        for agg in subs.values()
    )
    if total_n > 0:
        grand_acc = total_correct / total_n * 100
        print(f"  {'GRAND TOTAL':<30s}  {'':>35s}  {total_n:>4d}  {grand_acc:>5.1f}%")

    print(f"{'═' * 110}\n")


# ═════════════════════════════════════════════════════════════════════════════
#  VISUALIZATION
# ═════════════════════════════════════════════════════════════════════════════

def save_chart(all_results):
    """
    Save a grouped bar chart of accuracy per sub-phenomenon,
    color-coded by parent phenomenon.
    """
    from matplotlib.patches import Patch

    phenomenon_colors = {
        "Subject-Verb Agreement": "#4c72b0",
        "Reflexive Binding": "#55a868",
        "NPI": "#dd8452",
    }

    labels = []
    accuracies = []
    colors = []

    for phenomenon, subs in all_results.items():
        color = phenomenon_colors.get(phenomenon, "#999999")
        for sub_name, agg in subs.items():
            labels.append(sub_name)
            accuracies.append(agg["accuracy"])
            colors.append(color)

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(16, 7))

    bars = ax.bar(x, accuracies, color=colors, edgecolor="white", linewidth=0.8, width=0.7)

    # Value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.8,
            f"{height:.1f}%",
            ha="center", va="bottom", fontsize=8, fontweight="bold",
        )

    ax.set_ylabel("Force-Choice Accuracy (%)", fontsize=11)
    ax.set_title(
        f"GPT-2 Accuracy on Custom Minimal Pairs — Per Sub-Phenomenon",
        fontsize=13, fontweight="bold", pad=15,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 115)
    ax.axhline(y=50, color="gray", linestyle="--", linewidth=0.8, alpha=0.5, label="Chance (50%)")
    ax.grid(axis="y", alpha=0.25)

    # Legend for phenomena colors
    legend_elements = [
        Patch(facecolor=phenomenon_colors[p], label=p)
        for p in PHENOMENA_FOLDERS
        if p in all_results
    ]
    legend_elements.append(plt.Line2D([0], [0], color="gray", linestyle="--", linewidth=0.8, label="Chance (50%)"))
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9)

    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    save_path = os.path.join(RESULTS_DIR, "custom_data_results.png")
    plt.savefig(save_path, dpi=150)
    print(f"Chart saved to {save_path}")
    plt.close()


def save_results_table(all_results):
    """
    Render and save a formatted results table as an image
    (results/custom_data_table.png).
    """
    # Build table data
    rows = []
    for phenomenon, subs in all_results.items():
        phenom_n = 0
        phenom_correct = 0
        first = True
        for sub_name, agg in subs.items():
            phenom_n += agg["n"]
            phenom_correct += agg["n_correct"]
            phenom_label = phenomenon if first else ""
            first = False
            rows.append([
                phenom_label,
                sub_name,
                f"{agg['n_correct']}/{agg['n']}",
                f"{agg['accuracy']:.1f}%",
                f"{agg['avg_good_surprisal']:.3f}",
                f"{agg['avg_bad_surprisal']:.3f}",
                f"{agg['avg_confidence']:.3f}",
            ])
        # Phenomenon subtotal row
        if phenom_n > 0:
            phenom_acc = phenom_correct / phenom_n * 100
            rows.append([
                "", f"▸ {phenomenon} Total",
                f"{phenom_correct}/{phenom_n}",
                f"{phenom_acc:.1f}%",
                "", "", "",
            ])

    # Grand total
    total_n = sum(agg["n"] for subs in all_results.values() for agg in subs.values())
    total_correct = sum(agg["n_correct"] for subs in all_results.values() for agg in subs.values())
    grand_acc = total_correct / total_n * 100 if total_n else 0
    rows.append([
        "", "GRAND TOTAL",
        f"{total_correct}/{total_n}",
        f"{grand_acc:.1f}%",
        "", "", "",
    ])

    col_labels = [
        "Phenomenon", "Sub-Phenomenon", "Correct", "Acc %",
        "Surp(G)", "Surp(B)", "Confidence",
    ]

    n_rows = len(rows)
    fig_height = max(6, 1.0 + n_rows * 0.38)
    fig, ax = plt.subplots(figsize=(14, fig_height))
    ax.axis("off")
    ax.set_title(
        f"GPT-2 Custom Data Evaluation — Detailed Results ({MODEL_ID})",
        fontsize=14, fontweight="bold", pad=20,
    )

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    table.auto_set_column_width(col=list(range(len(col_labels))))

    # Style header
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")

    # Style subtotal / grand total rows
    for i, row_data in enumerate(rows, start=1):
        is_total = "Total" in row_data[1] or "GRAND" in row_data[1]
        for j in range(len(col_labels)):
            cell = table[i, j]
            if is_total:
                cell.set_facecolor("#ecf0f1")
                cell.set_text_props(fontweight="bold")
            else:
                cell.set_facecolor("#fafafa" if i % 2 == 0 else "white")

    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    save_path = os.path.join(RESULTS_DIR, "custom_data_table.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Table saved to {save_path}")
    plt.close()


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("  GPT-2 EVALUATION ON CUSTOM HAND-CRAFTED DATA")
    print(f"  Model: {MODEL_ID}")
    print("=" * 70)

    all_results = run_evaluation()
    print_summary_table(all_results)
    save_chart(all_results)
    save_results_table(all_results)
