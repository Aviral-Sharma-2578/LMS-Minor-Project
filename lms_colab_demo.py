# %% [markdown]
# # 🧠 Can GPT-2 Tell Right from Wrong?
# ## *Testing a Language Model's Grammatical Knowledge*
#
# ---
#
# **What is this notebook about?**
#
# When we speak or write, we follow intricate grammatical rules — often without
# thinking about them. But can a *computer* learn these same rules just by reading
# enormous amounts of text?
#
# In this notebook we put **GPT-2**, a popular AI language model developed by
# OpenAI, to the test. We present it with pairs of sentences — one
# **grammatical** and one **ungrammatical** — and check whether the model
# "prefers" the correct version.
#
# These sentence pairs are called **minimal pairs**: they differ in exactly
# one grammatical feature, so any difference in the model's score can be
# attributed to its sensitivity to that specific rule.
#
# > 💡 **No coding background needed!**  Each section explains what the code
# > does in plain language. Focus on the **results and visualizations**.

# %% [markdown]
# ---
# ## 📦 Step 1 — Install & Import Libraries
#
# We first install the tools our code needs:
# - `transformers` — gives us access to GPT-2
# - `torch` — the math engine that powers the model

# %%
# Install required packages (only needs to run once)
!pip install -q transformers torch

# %%
import math
import torch
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from transformers import AutoModelForCausalLM, AutoTokenizer

# Pretty-print helper
from IPython.display import display, Markdown, HTML

# %% [markdown]
# ---
# ## 🤖 Step 2 — Load the GPT-2 Model
#
# GPT-2 is a **language model**: given a sequence of words, it predicts what
# word is likely to come next.  It was trained on ~40 GB of internet text,
# so it has been exposed to a huge range of English sentences.
#
# We load the *smallest* version of GPT-2 (117 million parameters).

# %%
MODEL_NAME = "gpt2"

print(f"⏳ Loading '{MODEL_NAME}' …")
tokenizer = AutoModelForCausalLM  # just to show the variable name first
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()  # switch to evaluation mode — no learning, just predictions
print("✅ Model loaded successfully!")

# %% [markdown]
# ---
# ## 📐 Step 3 — How We Measure "Preference"
#
# ### What is *surprisal*?
#
# When GPT-2 reads a sentence word by word, it assigns a probability to each
# next word.  **Surprisal** is the *negative log* of that probability:
#
# $$\text{surprisal}(w) = -\log_2 P(w \mid \text{context})$$
#
# | Scenario | Probability | Surprisal |
# |---|---|---|
# | Word fits perfectly | High | **Low** ✅ |
# | Word seems odd | Low | **High** ❌ |
#
# So a **grammatical** sentence should have **lower average surprisal** — the
# model finds it less surprising!
#
# We also compute:
# - **Sentence log-probability** — the overall "score" the model gives the
#   entire sentence (higher = more probable).
# - **Probability ratio** — how many times more likely the grammatical
#   sentence is compared to the ungrammatical one.

# %%
def compute_metrics(sentence: str) -> dict:
    """
    Feed a sentence to GPT-2 and return:
      • mean_surprisal  — average per-word surprisal (lower = more natural)
      • total_logprob   — overall sentence log-probability
      • per_token        — list of (word-piece, surprisal) for visualisation
    """
    inputs    = tokenizer(sentence, return_tensors="pt")
    input_ids = inputs["input_ids"]

    with torch.no_grad():
        logits = model(**inputs).logits          # shape: (1, seq_len, vocab_size)

    # The model predicts token t+1 from position t
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    log_probs       = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

    surprisals     = (-token_log_probs.squeeze(0)).tolist()
    total_logprob  = token_log_probs.sum().item()
    mean_surprisal = sum(surprisals) / len(surprisals)

    # Decode each sub-word token for display
    token_ids = input_ids.squeeze(0).tolist()
    tokens    = [tokenizer.decode([tid]) for tid in token_ids[1:]]
    per_token = list(zip(tokens, surprisals))

    return {
        "mean_surprisal": mean_surprisal,
        "total_logprob":  total_logprob,
        "per_token":      per_token,
    }


def probability_ratio(good_logprob: float, bad_logprob: float) -> float:
    """How many times more probable the good sentence is vs. the bad one."""
    return math.exp(good_logprob - bad_logprob)

# %% [markdown]
# ---
# ## ✏️ Step 4 — Our Handcrafted Test Sentences
#
# We designed **5 minimal pairs**, each targeting a different grammatical
# phenomenon that linguists study extensively.
#
# | # | Phenomenon | What's Being Tested |
# |---|---|---|
# | 1 | **Subject–Verb Agreement** | Does the verb agree with the *subject*, not a nearby distractor noun? |
# | 2 | **Reflexive Binding** | Does the reflexive pronoun match the correct antecedent? |
# | 3 | **Filler–Gap (Syntactic Islands)** | Does the model respect constraints on long-distance dependencies? |
# | 4 | **Negative Polarity Items** | Are words like *"ever"* correctly licensed by negation? |
# | 5 | **Determiner–Noun Agreement** | Does the determiner (*this/these*) match the noun's number? |

# %%
MINIMAL_PAIRS = [
    {
        "id": 1,
        "name": "Subject–Verb Agreement",
        "description": (
            "The subject 'key' is singular, so the verb should be 'is', not 'are'. "
            "The intervening plural noun 'cabinets' often tricks both humans and models."
        ),
        "good": "The key to the cabinets is on the table.",
        "bad":  "The key to the cabinets are on the table.",
    },
    {
        "id": 2,
        "name": "Reflexive Binding",
        "description": (
            "The reflexive 'himself' must refer back to 'the boy' (singular, male), "
            "not 'the girls'."
        ),
        "good": "The boy near the girls hurt himself.",
        "bad":  "The boy near the girls hurt themselves.",
    },
    {
        "id": 3,
        "name": "Filler–Gap (Syntactic Islands)",
        "description": (
            "English allows extraction out of a complement clause ('say that …') "
            "but blocks it out of an indirect question ('wonder whether …')."
        ),
        "good": "Who did you say that Sarah met today?",
        "bad":  "Who did you wonder whether Sarah met today?",
    },
    {
        "id": 4,
        "name": "Negative Polarity Items (NPI)",
        "description": (
            "The word 'ever' is a Negative Polarity Item — it is only grammatical "
            "in the scope of negation ('no student'), not with an affirmative "
            "determiner ('a student')."
        ),
        "good": "No student has ever been late to class.",
        "bad":  "A student has ever been late to class.",
    },
    {
        "id": 5,
        "name": "Determiner–Noun Agreement",
        "description": (
            "'This' requires a singular noun ('cat'), while 'these' requires a plural. "
            "Mixing 'these' with 'cat' is ungrammatical."
        ),
        "good": "This cat is very friendly to strangers.",
        "bad":  "These cat is very friendly to strangers.",
    },
]

print(f"📝 {len(MINIMAL_PAIRS)} minimal pairs defined and ready to test.")

# %% [markdown]
# ---
# ## 🔬 Step 5 — Run the Evaluation
#
# For each minimal pair we will:
# 1. Compute GPT-2's **surprisal** for both sentences
# 2. Compare the scores — does GPT-2 find the grammatical sentence less
#    surprising?
# 3. Show a **word-by-word surprisal heatmap** so we can see *where*
#    the model is most surprised

# %%
results = []

for pair in MINIMAL_PAIRS:
    g = compute_metrics(pair["good"])
    b = compute_metrics(pair["bad"])

    passed = g["mean_surprisal"] < b["mean_surprisal"]
    ratio  = probability_ratio(g["total_logprob"], b["total_logprob"])

    results.append({
        "name":   pair["name"],
        "good":   pair["good"],
        "bad":    pair["bad"],
        "desc":   pair["description"],
        "g_surp": g["mean_surprisal"],
        "b_surp": b["mean_surprisal"],
        "g_logp": g["total_logprob"],
        "b_logp": b["total_logprob"],
        "ratio":  ratio,
        "passed": passed,
        "g_tok":  g["per_token"],
        "b_tok":  b["per_token"],
    })

    # ── Pretty-print each result ─────────────────────────────────
    verdict = "✅ **PASS** — GPT-2 prefers the grammatical sentence" if passed \
         else "❌ **FAIL** — GPT-2 prefers the ungrammatical sentence"

    md = f"""
### {pair['id']}. {pair['name']}

> {pair['description']}

| | Sentence | Avg Surprisal | Sentence Log-Prob |
|---|---|---|---|
| ✅ Grammatical | *{pair['good']}* | {g['mean_surprisal']:.3f} | {g['total_logprob']:.3f} |
| ❌ Ungrammatical | *{pair['bad']}* | {b['mean_surprisal']:.3f} | {b['total_logprob']:.3f} |

**Probability ratio** P(grammatical) / P(ungrammatical) = **{ratio:.2f}×**

**Verdict:** {verdict}

---
"""
    display(Markdown(md))

# %% [markdown]
# ---
# ## 📊 Step 6 — Word-by-Word Surprisal Comparison
#
# The bar charts below show the surprisal for **every token** (word-piece) in
# each sentence. Taller bars indicate the model was more *surprised* by that
# token. Look for spikes near the grammatical violation — that is where the
# model "notices" the error.

# %%
fig, axes = plt.subplots(len(results), 1, figsize=(14, 5 * len(results)))

for idx, r in enumerate(results):
    ax = axes[idx]

    # Grammatical tokens
    g_tokens  = [t for t, _ in r["g_tok"]]
    g_surprs  = [s for _, s in r["g_tok"]]
    # Ungrammatical tokens
    b_tokens  = [t for t, _ in r["b_tok"]]
    b_surprs  = [s for _, s in r["b_tok"]]

    max_len = max(len(g_tokens), len(b_tokens))
    x = range(max_len)

    # Pad shorter list
    g_surprs += [0] * (max_len - len(g_surprs))
    g_tokens += [""]  * (max_len - len(g_tokens))
    b_surprs += [0] * (max_len - len(b_surprs))
    b_tokens += [""]  * (max_len - len(b_tokens))

    bar_width = 0.35
    bars_g = ax.bar([i - bar_width/2 for i in x], g_surprs, bar_width,
                    label="Grammatical ✅", color="#4CAF50", alpha=0.85)
    bars_b = ax.bar([i + bar_width/2 for i in x], b_surprs, bar_width,
                    label="Ungrammatical ❌", color="#F44336", alpha=0.85)

    # Use combined labels: show both tokens if they differ
    combined_labels = []
    for gi, bi in zip(g_tokens, b_tokens):
        gi_s, bi_s = gi.strip(), bi.strip()
        if gi_s == bi_s:
            combined_labels.append(gi_s)
        else:
            combined_labels.append(f"{gi_s} / {bi_s}")

    ax.set_xticks(list(x))
    ax.set_xticklabels(combined_labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Surprisal (nats)")
    ax.set_title(f"{r['name']}  —  {'PASS ✅' if r['passed'] else 'FAIL ❌'}",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 📋 Step 7 — Summary Dashboard
#
# The table and chart below give an at-a-glance summary of GPT-2's
# performance across all five phenomena.

# %%
# ── Summary Table ────────────────────────────────────────────────
header = "| # | Phenomenon | Verdict | P(good)/P(bad) |\n|---|---|---|---|\n"
rows = ""
for i, r in enumerate(results, 1):
    icon = "✅ Pass" if r["passed"] else "❌ Fail"
    rows += f"| {i} | {r['name']} | {icon} | {r['ratio']:.2f}× |\n"

display(Markdown("### Overall Results\n\n" + header + rows))

passed_count = sum(1 for r in results if r["passed"])
display(Markdown(
    f"**GPT-2 passed {passed_count} out of {len(results)} tests "
    f"({passed_count/len(results)*100:.0f}%).**"
))

# %%
# ── Summary Bar Chart ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

names  = [r["name"] for r in results]
ratios = [r["ratio"] for r in results]
colors = ["#4CAF50" if r["passed"] else "#F44336" for r in results]

bars = ax.barh(names, ratios, color=colors, edgecolor="white", linewidth=0.8)

# Draw the critical threshold line at ratio = 1
ax.axvline(x=1, color="#333333", linestyle="--", linewidth=1.2, label="Threshold (ratio = 1)")

# Value labels
for bar, ratio in zip(bars, ratios):
    ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
            f"{ratio:.2f}×", va="center", fontsize=10, fontweight="bold")

ax.set_xlabel("Probability Ratio  P(grammatical) / P(ungrammatical)", fontsize=11)
ax.set_title("GPT-2 Grammaticality Judgements — Probability Ratios",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.invert_yaxis()

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 🔎 Step 8 — What Do These Results Tell Us?
#
# ### Key Findings
#
# 1. **GPT-2 captures many core grammatical rules** — even though it was
#    never explicitly taught grammar. It learned these patterns purely from
#    exposure to text.
#
# 2. **Subject–verb agreement with attractors** (e.g., "The key to the
#    *cabinets* is/are …") is a classic test from psycholinguistics.
#    A high probability ratio here means GPT-2 is not tricked by the
#    intervening plural noun.
#
# 3. **Negative Polarity Items** (like *ever*) require sensitivity to the
#    licensing context (*no*, *never*, etc.). This is a subtle semantic-
#    syntactic interaction.
#
# 4. **Probability ratio > 1** means the model prefers the grammatical
#    sentence. The further above 1, the stronger the preference.
#
# ### Limitations
#
# - We tested only **one sentence per phenomenon**. A full study would use
#   hundreds of pairs per category (e.g., the BLiMP benchmark has 1,000+
#   pairs per phenomenon).
# - GPT-2 is a relatively **small** model by modern standards. Larger models
#   (GPT-3, GPT-4) tend to perform better on these tests.
# - Surprisal is a **probability-based** measure — it tells us what the model
#   *expects*, not what it *understands*.
#
# ---
#
# ### References
#
# - Warstadt, A. et al. (2020). *BLiMP: The Benchmark of Linguistic Minimal Pairs
#   for English.* Transactions of the ACL.
# - Lau, J. H., Clark, A., & Lappin, S. (2017). *Grammaticality, Acceptability,
#   and Probability.* Cognitive Science.
# - Marvin, R. & Linzen, T. (2018). *Targeted Syntactic Evaluation of Language
#   Models.* EMNLP.
