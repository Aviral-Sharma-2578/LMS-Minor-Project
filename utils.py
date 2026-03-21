"""
utils.py — Shared Utilities for LMS Project
=============================================
Common model loading, sentence metrics, BLiMP dataset caching,
and shared constants used by lms.py and blimp_analysis.py.
"""

import json
import math
import os
import warnings

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_ID = "gpt2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Directory for cached BLiMP datasets (relative to this file)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BLIMP_CACHE_DIR = os.path.join(_SCRIPT_DIR, "data", "blimp")

# ── BLiMP sub-datasets shared across scripts ────────────────────────────────
BLIMP_SUBSETS = [
    {"phenomenon": "Subject-Verb Agreement",        "filter": "anaphor_gender_agreement"},
    {"phenomenon": "Reflexive Binding",              "filter": "anaphor_number_agreement"},
    {"phenomenon": "Filler-Gap / Syntactic Islands", "filter": "wh_island"},
    {"phenomenon": "Negative Polarity Items (NPI)",  "filter": "npi_present_1"},
    {"phenomenon": "Determiner-Noun Agreement",      "filter": "determiner_noun_agreement_1"},
]


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════════

# Module-level cache so the model is loaded at most once per process.
_model = None
_tokenizer = None


def load_model():
    """
    Load and return (model, tokenizer).

    The model is cached after the first call so subsequent calls are free.
    """
    global _model, _tokenizer

    if _model is not None:
        return _model, _tokenizer

    print(f"Loading model '{MODEL_ID}' on {DEVICE} …")
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    _model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(DEVICE)
    _model.eval()
    print("Model loaded successfully!\n")

    return _model, _tokenizer


# ═══════════════════════════════════════════════════════════════════════════════
#  SENTENCE METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(sentence: str, model=None, tokenizer=None) -> dict:
    """
    Compute language-model metrics for a single sentence.

    If *model* and *tokenizer* are not supplied, the shared model
    returned by ``load_model()`` is used automatically.

    Returns a dict with:
      n_tokens        – number of tokens (including first)
      mean_surprisal  – average per-token negative log-likelihood
      total_logprob   – sum of per-token log-probabilities
      perplexity      – exp(mean_surprisal)
      per_token       – list of (token_str, surprisal) tuples
    """
    if model is None or tokenizer is None:
        model, tokenizer = load_model()

    inputs = tokenizer(sentence, return_tensors="pt").to(DEVICE)
    input_ids = inputs["input_ids"]

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

    token_surprisals = (-token_log_probs.squeeze(0)).tolist()
    total_logprob = token_log_probs.sum().item()
    mean_surprisal = sum(token_surprisals) / len(token_surprisals)
    perplexity = math.exp(mean_surprisal)
    n_tokens = input_ids.shape[1]

    # Human-readable token ↔ surprisal pairs
    token_ids = input_ids.squeeze(0).tolist()
    tokens = [tokenizer.decode([tid]) for tid in token_ids[1:]]
    per_token = list(zip(tokens, token_surprisals))

    return {
        "n_tokens": n_tokens,
        "mean_surprisal": mean_surprisal,
        "total_logprob": total_logprob,
        "perplexity": perplexity,
        "per_token": per_token,
    }


def probability_ratio(good_logprob: float, bad_logprob: float) -> float:
    """exp(log P(good) – log P(bad))  =  P(good) / P(bad)"""
    return math.exp(good_logprob - bad_logprob)


# ═══════════════════════════════════════════════════════════════════════════════
#  BLiMP DATASET CACHING
# ═══════════════════════════════════════════════════════════════════════════════

def load_blimp_subset(subset_name: str):
    """
    Load a BLiMP subset, using a local JSON cache when available.

    On first call for a given *subset_name*, the dataset is downloaded from the
    HF Hub and saved to ``data/blimp/<subset_name>.json``.  Subsequent calls
    read directly from the local file — no network access required.

    Returns a list of dicts, each with at least 'sentence_good' and
    'sentence_bad' keys.
    """
    os.makedirs(BLIMP_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(BLIMP_CACHE_DIR, f"{subset_name}.json")

    if os.path.exists(cache_path):
        print(f"  Loading from cache: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # Download from HF Hub
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit(
            "The 'datasets' package is required.  Install it with:\n"
            "  pip install datasets"
        )

    print(f"  Downloading from HF Hub: nyu-mll/blimp / {subset_name} …")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = load_dataset("nyu-mll/blimp", subset_name, split="train")

    # Convert to plain list-of-dicts and cache locally
    rows = [row for row in ds]
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)

    print(f"  Cached to: {cache_path}")
    return rows
