"""
lms.py — Psycholinguistic Evaluation of GPT-2
==============================================
Tests GPT-2 on 5 linguistic phenomena using:
  • Hand-crafted minimal pairs
  • BLiMP benchmark (nyu-mll/blimp) samples

Metrics reported per pair:
  • Mean surprisal (NLL loss)
  • Total sentence log-probability
  • Per-token surprisal breakdown
  • Probability ratio  P(good) / P(bad)
  • Force-choice accuracy (aggregated over BLiMP samples)

Produces a summary table + bar-chart saved to results.png
"""

import math
import random
import warnings

import torch
import matplotlib.pyplot as plt

from transformers import AutoModelForCausalLM, AutoTokenizer

# Attempt to import datasets; give a helpful message if missing
try:
    from datasets import load_dataset
except ImportError:
    raise SystemExit(
        "The 'datasets' package is required.  Install it with:\n"
        "  pip install datasets"
    )

# ── Reproducibility ──────────────────────────────────────────────────────────
random.seed(42)

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_ID = "gpt2"
BLIMP_SAMPLES_PER_SUBSET = 100        # pairs to evaluate per BLiMP sub-dataset
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Load Model & Tokenizer ──────────────────────────────────────────────────
print(f"Loading model '{MODEL_ID}' on {DEVICE} …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(DEVICE)
model.eval()
print("Model loaded successfully!\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  EVALUATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(sentence: str) -> dict:
    """
    Returns a dict with:
      mean_surprisal   – average per-token negative log-likelihood
      total_logprob    – sum of per-token log-probabilities (length-sensitive)
      per_token        – list of (token_str, surprisal) tuples
    """
    inputs = tokenizer(sentence, return_tensors="pt").to(DEVICE)
    input_ids = inputs["input_ids"]

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits                       # (1, seq_len, vocab)

    # Shift: logits[t] predicts token[t+1]
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)  # (1, seq-1)

    token_surprisals = (-token_log_probs.squeeze(0)).tolist()       # list[float]
    total_logprob = token_log_probs.sum().item()
    mean_surprisal = sum(token_surprisals) / len(token_surprisals)

    # Human-readable token ↔ surprisal pairs
    token_ids = input_ids.squeeze(0).tolist()
    tokens = [tokenizer.decode([tid]) for tid in token_ids[1:]]    # skip first (no prediction)
    per_token = list(zip(tokens, token_surprisals))

    return {
        "mean_surprisal": mean_surprisal,
        "total_logprob": total_logprob,
        "per_token": per_token,
    }


def probability_ratio(good_logprob: float, bad_logprob: float) -> float:
    """exp(log P(good) – log P(bad))  =  P(good) / P(bad)"""
    return math.exp(good_logprob - bad_logprob)


# ═══════════════════════════════════════════════════════════════════════════════
#  HAND-CRAFTED MINIMAL PAIRS  (5 phenomena)
# ═══════════════════════════════════════════════════════════════════════════════

PHENOMENA = [
    {
        "id": 1,
        "name": "Subject-Verb Agreement",
        "good": "The key to the cabinets is on the table.",
        "bad":  "The key to the cabinets are on the table.",
    },
    {
        "id": 2,
        "name": "Reflexive Binding",
        "good": "The boy near the girls hurt himself.",
        "bad":  "The boy near the girls hurt themselves.",
    },
    {
        "id": 3,
        "name": "Filler-Gap / Syntactic Islands",
        "good": "Who did you say that Sarah met today?",
        "bad":  "Who did you wonder whether Sarah met today?",
    },
    {
        "id": 4,
        "name": "Negative Polarity Items (NPI)",
        "good": "No student has ever been late to class.",
        "bad":  "A student has ever been late to class.",
    },
    {
        "id": 5,
        "name": "Determiner-Noun Agreement",
        "good": "This cat is very friendly to strangers.",
        "bad":  "These cat is very friendly to strangers.",
    },
]


def evaluate_handcrafted():
    """Evaluate hand-crafted minimal pairs and print rich per-pair output."""
    print("=" * 70)
    print("  PART 1 — HAND-CRAFTED MINIMAL PAIRS  (5 Phenomena)")
    print("=" * 70, "\n")

    results = []

    for p in PHENOMENA:
        g = compute_metrics(p["good"])
        b = compute_metrics(p["bad"])

        passed = g["mean_surprisal"] < b["mean_surprisal"]
        ratio = probability_ratio(g["total_logprob"], b["total_logprob"])

        print(f"--- Phenomenon {p['id']}: {p['name']} ---")
        print(f"  Grammatical:    {p['good']}")
        print(f"    Mean surprisal : {g['mean_surprisal']:.4f}")
        print(f"    Sentence log-P : {g['total_logprob']:.4f}")
        print(f"  Ungrammatical:  {p['bad']}")
        print(f"    Mean surprisal : {b['mean_surprisal']:.4f}")
        print(f"    Sentence log-P : {b['total_logprob']:.4f}")
        print(f"  P(good)/P(bad)  : {ratio:.4f}")
        print()

        # Per-token breakdown
        print("  Token-level surprisal (grammatical):")
        for tok, s in g["per_token"]:
            bar = "█" * int(s)
            print(f"    {tok:>15s}  {s:6.2f}  {bar}")
        print()

        if passed:
            print("  Result: ✅ PASSED — model prefers the grammatical sentence")
        else:
            print("  Result: ❌ FAILED — model prefers the ungrammatical sentence")
        print("-" * 70, "\n")

        results.append({
            "name": p["name"],
            "passed": passed,
            "ratio": ratio,
        })

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  BLiMP INTEGRATION
# ═══════════════════════════════════════════════════════════════════════════════

# Mapping: phenomenon name → BLiMP filter value (the 'linguistics_term' field)
BLIMP_SUBSETS = [
    {
        "phenomenon": "Subject-Verb Agreement",
        "filter": "anaphor_gender_agreement",
    },
    {
        "phenomenon": "Reflexive Binding",
        "filter": "anaphor_number_agreement",
    },
    {
        "phenomenon": "Filler-Gap / Syntactic Islands",
        "filter": "wh_island",
    },
    {
        "phenomenon": "Negative Polarity Items (NPI)",
        "filter": "npi_present_1",
    },
    {
        "phenomenon": "Determiner-Noun Agreement",
        "filter": "determiner_noun_agreement_1",
    },
]


def evaluate_blimp():
    """Download BLiMP sub-datasets and evaluate GPT-2 on sampled pairs."""
    print("\n" + "=" * 70)
    print("  PART 2 — BLiMP BENCHMARK EVALUATION")
    print("=" * 70, "\n")

    blimp_results = []

    for entry in BLIMP_SUBSETS:
        subset_name = entry["filter"]
        phenomenon  = entry["phenomenon"]

        print(f"Loading BLiMP subset: {subset_name} …")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = load_dataset("nyu-mll/blimp", subset_name, split="train")

        # Sample
        n = min(BLIMP_SAMPLES_PER_SUBSET, len(ds))
        indices = random.sample(range(len(ds)), n)

        correct = 0
        total_ratio = 0.0

        for idx in indices:
            row = ds[idx]
            g = compute_metrics(row["sentence_good"])
            b = compute_metrics(row["sentence_bad"])

            pair_correct = g["total_logprob"] > b["total_logprob"]
            if pair_correct:
                correct += 1
            total_ratio += probability_ratio(g["total_logprob"], b["total_logprob"])

        accuracy = correct / n * 100
        avg_ratio = total_ratio / n

        print(f"  Phenomenon       : {phenomenon}")
        print(f"  BLiMP subset     : {subset_name}")
        print(f"  Pairs evaluated  : {n}")
        print(f"  Force-choice acc : {accuracy:.1f}%")
        print(f"  Avg P(good)/P(bad): {avg_ratio:.4f}")
        print("-" * 70, "\n")

        blimp_results.append({
            "phenomenon": phenomenon,
            "subset": subset_name,
            "n": n,
            "accuracy": accuracy,
            "avg_ratio": avg_ratio,
        })

    return blimp_results


# ═══════════════════════════════════════════════════════════════════════════════
#  SUMMARY & VISUALISATION
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary(handcrafted, blimp):
    """Print a consolidated summary table."""
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)

    # Hand-crafted
    hc_pass = sum(1 for r in handcrafted if r["passed"])
    print(f"\n  Hand-crafted pairs : {hc_pass}/{len(handcrafted)} passed")
    for r in handcrafted:
        status = "✅" if r["passed"] else "❌"
        print(f"    {status}  {r['name']:40s}  P-ratio {r['ratio']:.4f}")

    # BLiMP
    if blimp:
        overall_acc = sum(r["accuracy"] for r in blimp) / len(blimp)
        print(f"\n  BLiMP overall accuracy : {overall_acc:.1f}%")
        for r in blimp:
            print(f"    {r['accuracy']:5.1f}%  {r['phenomenon']:40s}  ({r['subset']})")

    print("=" * 70, "\n")
    return blimp


def save_chart(blimp):
    """Save a bar chart of BLiMP accuracy per phenomenon to results.png."""
    labels = [r["phenomenon"] for r in blimp]
    accs   = [r["accuracy"] for r in blimp]

    x = range(len(labels))

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(x, accs, color="#dd8452", edgecolor="#b5651d", linewidth=0.6)

    ax.set_ylabel("Force-Choice Accuracy (%)")
    ax.set_title(f"BLiMP Evaluation — {MODEL_ID}")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylim(0, 110)

    # Value labels
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig("results.png", dpi=150)
    print("Chart saved to results.png")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    hc_results    = evaluate_handcrafted()
    blimp_results = evaluate_blimp()
    print_summary(hc_results, blimp_results)
    save_chart(blimp_results)