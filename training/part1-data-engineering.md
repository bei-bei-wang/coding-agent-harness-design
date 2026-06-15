# Part 1 — Data Engineering: Building an Agent Training Set From Scratch

## Preface

This series documents how we trained an 8B open-source model into a tool-calling Agent that surpassed closed-source frontier models, for a B2B client's bid-response system. Four parts cover everything from data to production deployment — there were far more pitfalls than what's written here; I picked the ones with the most reuse value.

A few things you might find interesting: we tried directly mixing SFT+DPO, and hard cases ended up **5 points worse** than pure SFT; we revised the reward function three times, and each version got punked by the model's "gaming behavior" (v2's model learned to fake ignorance to score high); finally we did GRPO online RL, and the first version exhibited **tool-call collapse** — the model learned to skip tools and just guess answers. All these pitfalls will be unpacked.

The whole project isn't just training — behind it is an 8-Agent collaborative system. But this series focuses solely on the training thread; if there's interest in the system architecture I'll write it up separately.

- **Part 1 (this post):** Project background + how training data was "washed" out of production
- **Part 2:** Four-stage curriculum (SFT → DPO → on-policy → GRPO), and why you can't cook them in one pot
- **Part 3:** Three iterations of the reward function — from binary reward to 5-head MoE RM + generative verifier
- **Part 4:** Teaching the model to say "I don't know" + confidence-based routing deployment, cutting cost from $X down to $4

## 1. Project Background

This project was an automated bid-response system we built for a major electrical-equipment company. The client's scenario is very concrete: the client receives a product spec sheet (PDF/Excel/Word/even JSON) — anywhere from a few pages to several hundred pages of electrical-equipment technical parameters — and needs to extract several hundred to several thousand fields line by line within a tight window, normalize them, run compliance checks, and finally fill them into the client's own quotation template. Previously this took several engineers half a day of manual cleanup; the client's expectation was that with AI, a project's manual workload would drop from weeks to days.

The whole system is an 8-Agent collaborative architecture. Simplified, it looks like this:

```
Planner Agent          (plans document processing flow)
  ├── Document Agent   (parsing various formats, layout recognition, OCR fixes)
  ├── Matcher Agent    (field extraction & matching, unit normalization) ← focus of this post
  ├── Verifier Agent   (cross-field consistency check)                   ← focus of this post
  ├── Compliance Agent (compliance rule checks)
  ├── Risk Agent       (quotation risk assessment)
  ├── Writer Agent     (generates response document)
  └── Curator Agent    (final formatting)
```

The model we trained this time is for the **Matcher** and **Verifier**. These two Agents account for about **95%+** of the system's LLM call volume. For example, extracting 2000 fields with an average of 6 tool calls per row and 1.3 retries, plus Verifier cross-validation, comes out to roughly **15,000 calls per document**. Planner / Writer / Curator are either rule-based or single-turn, low volume, not in this training's scope.

Also, **domain knowledge gaps** are a defect of general-purpose models — they don't recognize abbreviations. For example, we ran a simple test asking several models:

> "Ur = 6.8 V" in the electrical parameter table of a product spec sheet — what does it stand for?

| Model | Answer |
|---|---|
| Llama-3.1-8B-Instruct | "Probably some voltage reference value" (wrong) |
| Qwen3-8B-Instruct | "Ur usually stands for voltage regulation range" (wrong) |
| Closed-source frontier (low-end) | "Reference voltage" (confidently wrong) |
| Closed-source frontier (high-end) | "Rated voltage" (correct) |

In IEC 60664, Ur is **rated voltage**, not reference. Vth is **threshold voltage**, Iddq is **quiescent supply current**, t_pd is **propagation delay**.

These abbreviations aren't a "model isn't big enough" problem — it's a training-data-distribution problem. Scoring 90 on MMLU doesn't help you recognize Ur.

### Decision: train an 8B domain model

With these two things stacked, the conclusion was clear: train our own 8B model, hand the Matcher and Verifier work over to it, and fallback the remaining few hard cases to the closed-source frontier model. In theory we could reach near-Sonnet quality. This wasn't blind confidence — we found a reference: a paper called **Agent Q** that on OS-World pushed Llama-3-70B's success rate from zero-shot 18.6% to **81.7%**. That 4×+ headroom can't be reached by general-purpose SFT — it requires training targeted at the Agent's behavior itself. That gave us the conviction to start.

## 2. Why Agent Training Data Is Especially Hard

What actually blocked us in this whole project wasn't model selection or compute — it was data. I want to spend some words here, because most teams underestimate this part.

### Ordinary SFT data vs Agent SFT data

Ordinary SFT data looks like this:

```json
{
  "instruction": "Translate this Chinese to English: The weather is nice today.",
  "output": "The weather is really nice today."
}
```

One (input, output) pair. The annotator glances at the input, writes an output, very low cost.

Agent SFT data looks like this (prompt simplified + translated for readability):

```json
{
  "trajectory_id": "xxx",
  "task_type": "field_classification",
  "system": "You are the DocSpec field classification assistant. Tools: [lookup_taxonomy, search_examples, ask_layout_worker, abstain].",
  "user_input": {
    "row_text": "Ur, max .... 6.8V",
    "context_block": "5. Electrical characteristics (Tj = 25°C, unless otherwise specified)"
  },
  "trajectory": [
    {
      "step": 1,
      "role": "assistant",
      "thought": "The abbreviation Ur in IEC 60664 is typically Rated voltage. But this is in the electrical characteristics section, so use a tool to confirm classification first.",
      "action": {
        "tool": "lookup_taxonomy",
        "args": {"abbr": "Ur", "category": "electrical"}
      },
      "label": {"action_correct": true, "thought_quality": 0.9}
    },
    {
      "step": 2,
      "role": "tool",
      "name": "lookup_taxonomy",
      "content": {
        "matches": [
          {"name": "Rated voltage", "confidence": 0.92, "source": "IEC 60664"},
          {"name": "Reference voltage", "confidence": 0.31, "source": "general"}
        ]
      }
    },
    {
      "step": 3,
      "role": "assistant",
      "thought": "Rated voltage confidence is 0.92, consistent with context, no further query needed.",
      "action": {
        "tool": "final_answer",
        "args": {
          "field_name": "Rated voltage",
          "value": "6.8 V",
          "confidence": 0.92,
          "evidence_span": "Ur, max .... 6.8V"
        }
      },
      "label": {"action_correct": true, "outcome_correct": true}
    }
  ],
  "meta": {
    "construction_path": "production_filtered",
    "toolformer_useful": true,
    "alternative_paths_count": 3
  }
}
```

A single trajectory averages 8 steps; each step's thought + action + observation totals ~300 tokens, full trajectory ~2900 tokens. Token count alone is **6× ordinary SFT data**.

Annotation is even more demanding. The annotator has to judge not only whether the final answer is correct, but also:

- Should the first step call a tool? Or does the model already know — wasting a call?
- Are the tool arguments right? Did "Ur" get written as "voltage"?
- Are thought and action consistent? Mouth says "look up taxonomy," hands call "search"?
- When a middle step fails and retries — is that reasonable retry or a death loop?
- Is the final confidence labeled reasonably?

This means annotators need domain knowledge to review, and reviewing a single trajectory costs a lot.

### 2.2 "Single correct path" is a false premise

A subtler trap: **Agent tasks have no unique correct answer.**

For a row `Vth(typ) = 0.7 V at 25°C`, there are at least three reasonable paths:

- Directly `lookup_taxonomy("Vth")` → get threshold voltage → answer
- First `search_examples("Vth typ")` to see how similar specs label it → then confirm
- First ask layout worker `ask_layout_worker(...)` to confirm which table this row belongs to → then decide

All three are correct; they differ only in efficiency. If your training data only labels one (say only path 1), the model learns an extremely narrow policy: always `lookup_taxonomy`. Once production hits an abbreviation not in the taxonomy, the model loops — it has never seen another solution.

This is the common weakness of ToolBench, AgentInstruct, and early Agent datasets: essentially "single trajectory + outcome reward," and the model learns brittle shortcuts that collapse on slight distribution shift.

## 3. Our Three Data Paths

The summary problem: how do we get sufficient quantity, multi-strategy-covering, **failure-mode-inclusive** Agent trajectory data at controllable cost?

In the end we ran three paths in parallel:

> *Agent Training Data Pipeline*

**On multilingual data:** Our client covers global markets — production data language distribution is roughly 40% English, 25% Spanish, 15% Portuguese, 10% Chinese, 10% other (German/Vietnamese/etc.). Non-English data forms a natural augmentation layer — the same field type (e.g., "rated voltage") has completely different phrasings, abbreviations, and unit conventions across languages; the model has to learn cross-lingual alignment. We didn't do human translation augmentation (introduces translation-ese); we used real production trajectories in each language, letting the model learn multilinguality from the data itself.

### Path A: Production trajectories + usefulness filtering

This was the highest-volume path. Source: in the two months before we'd trained any model, the pipeline ran on pure Agent + closed-source frontier API, generating raw trajectories. The raw stockpile looks big, but usable data isn't much — it's full of:

- Redundant steps where the model called tools to "look busy"
- Identical retry loops repeating the same attempt
- Trajectories that actually failed in business terms but didn't crash mid-way, so got logged

Our filtering had four steps:

**Step 1. Completeness filter:** trajectory must end with `final_answer`, no mid-trajectory crash.

**Step 2. Business correctness filter:** human sampling + Sonnet self-check + client downstream sign-off — triple confirmation. This step is the harshest cut.

**Step 3. Tool-call usefulness filter (the critical one):** borrowed from **Toolformer** — if a tool call doesn't substantively help the final answer, it should be removed.

The core idea in one line: cut a tool-call step out of the trajectory and see if the model still produces the correct answer. If yes, that step was redundant.

Concretely:

```python
def usefulness_gain(trajectory, step_idx, ref_model):
    """
    Measures the "usefulness" of the tool call at step_idx in trajectory.

    Args:
      trajectory: a complete ReAct trajectory (with all Thought/Action/Observation steps)
      step_idx: the step number to evaluate (e.g., step 3 is a semantic_search call)
      ref_model: a reference model used to evaluate "given this context, probability of
                 generating the correct final_answer". We use a Qwen3-8B-Base bootstrap
                 checkpoint quickly SFT'd on a small unfiltered batch (~5k samples),
                 NOT the final Stage 1 model — to avoid the circular dependency of
                 "using Stage 1 to filter Stage 1's training data." This bootstrap
                 model is weak (F1 ~0.55) but good enough to judge "did this tool
                 call help prediction."

    Returns:
      gain > 0: this tool call helped (with it, model more likely to give correct answer)
      gain ≤ 0: this tool call was useless or harmful (delete it and model still answers, maybe better)
    """
    # Full trajectory (including step_idx)
    full = trajectory

    # Delete step_idx and its corresponding tool return (observation)
    # E.g., original: [Thought1, Search, Result, Thought2, Verify, Result2, Answer]
    # After deleting step 1: [Thought1, Thought2, Verify, Result2, Answer]
    truncated = drop_step_and_observation(trajectory, step_idx)

    # Use reference model to score: log-probability of generating correct final_answer
    # given the preceding reasoning
    # Higher logp = model more "confident" it can produce the correct answer
    logp_full = ref_model.score(full.until_final, full.final_answer)
    logp_drop = ref_model.score(truncated.until_final, full.final_answer)

    # With this step → high logp; without it → low logp → gain > 0 → useful
    # With this step → logp unchanged or lower → gain ≤ 0 → redundant
    return logp_full - logp_drop
```

Example to help with intuition:

```
Original trajectory (5 steps):
  Step 1: Thought "need to look up taxonomy" → Action: lookup_taxonomy("Ur") → Obs: "Rated voltage"
  Step 2: Thought "confirm unit" → Action: unit_convert(bar, bar) → Obs: "no conversion needed"
  Step 3: Thought "verify section" → Action: cross_reference(CB, CB_R34) → Obs: "consistent"
  Step 4: Final Answer: CB_R34, confidence 0.94

Evaluating Step 2 (unit_convert) usefulness:
  - With full trajectory, probability of CB_R34: logp = -0.12 (very high)
  - After removing Step 2, probability of CB_R34: logp = -0.14 (still very high, barely changed)
  - gain = -0.12 - (-0.14) = 0.02 → near zero, this unit_convert barely helped
    (units were already the same, looking it up was wasteful)

Evaluating Step 1 (lookup_taxonomy) usefulness:
  - With full trajectory: logp = -0.12
  - After removing Step 1: logp = -2.3 (cliff drop! without taxonomy lookup, model has no idea what Ur is)
  - gain = -0.12 - (-2.3) = 2.18 → very high, this step is critical
```

We compute gain for every step of every trajectory, then count the share of "gain ≤ 0" steps. If more than 30% of a trajectory's steps are useless, the entire trajectory is dropped — it represents a "tool-call-spamming" inefficient strategy the model shouldn't learn.

The side-effect of this step is interesting: **after training, deployed tool calls were 40% fewer than the Sonnet pipeline.** That cost saving comes directly from data filtering, not from the model getting smarter.

**Step 4. Diversity sampling:** bucket by task_type × difficulty × language × tool_combination (4 dimensions), cap 800 per bucket, to prevent hot trajectories from over-representing (e.g., English "Rated voltage" — a frequent simple field — doesn't need 2000 examples; 80 is enough). Final yield: **40k**.

### Path B: Multi-path search (one input → multiple correct strategies)

Path A's data has one trajectory per input. As noted, this teaches the model narrow strategies. Path B fixes this: for the same input, find multiple independent correct paths (typically 3–5).

Method: use a **larger closed-source frontier model** to run depth-first search on 3,000 high-difficulty inputs:

> *DFSDT Multi-Path Search Tree*

Two conditions must both be met for "correct":

1. `final_answer` matches ground truth
2. Every `thought` in the trajectory has no hallucination (same Opus-based NLI check — ensure facts mentioned in thought correspond to something in observation)

Condition 2 is critical. We initially only checked final_answer, and a fair number of "final answer right but middle thoughts running wild" trajectories slipped through — originally generated by Sonnet; we switched to Opus because of this issue, but it still happened. Models trained on this data learn that "you can BS your way to correct," which is worse.

3,000 inputs × ~5 paths avg → **~15k diversity trajectories**. The 3,000 inputs deliberately covered all languages (~500 hard cases per language) to ensure the learned "multi-strategy" isn't English-only.

### Path C: Learning from failures (preference + rejection sampling)

Path A and Path B are high-quality success trajectories. But the model also needs to know what wrong paths look like — only seeing good data, it doesn't know where the boundary is.

Two sub-paths:

**Preference pairs** (borrowed from Agent Q's idea — we don't need MCTS, our state space isn't that large):

```
For each input:
  Have an early SFT checkpoint sample 8 trajectories (temperature=0.8)
  Sort by outcome reward
  Best 1 → winner
  Worst 1 (must have wrong outcome) → loser
  Form (winner, loser) pair
```

Final yield: **12k preference pairs**, mainly for the later DPO stage.

**Rejection samples** (independent failure case set):

We separately kept ~**8k independent failure trajectories**, ungrouped, labeled with failure mode. This was used separately for training the reward model and calibration head later.

Worth noting the failure modes. I tallied the top ones:

| Failure mode | Share | Example |
|---|---|---|
| Premature `final_answer` (guessed without tools) | 30%+ | Directly guessing Ur = unknown reference |
| Tool-call loop (same tool 3+ times) | 20%+ | `lookup_taxonomy` called 5 times |
| Treating `abstain` (give up, fallback) as a lazy option | ~20% | First time uncertain → abstain |
| Tool argument hallucination | ~15% | Called `lookup_taxonomy(abbr="voltage")` but abbr should be "Vth" |
| Thought–action mismatch | ~10% | Thought: lookup; Action: search |
| Other | 5%+ | — |

These failure modes become targets for the reward function and abstention training to penalize and correct — covered in later parts; this part focuses on data prep.

### Final data scale

Stitching the three paths together:

- **Path A:** ~40k filtered production trajectories (with per-step labels, 6 languages)
- **Path B:** ~15k multi-path trajectories (same input → multiple correct strategies)
- **Path C:** ~12k preference pairs + ~8k independent rejection samples

### Next post

Data done — next post is training. We didn't cook 55k trajectories + 20k preference/rejection in one pot — tried it, F1 was 0.85 on easy cases but **worse than pure SFT on hard cases**. Settled on a 4-stage curriculum: Imitate (pure SFT for foundations) → Explore (hard-SFT + first-round DPO) → Self-Improve (on-policy self-play) → GRPO online RL. Hyperparams and pitfalls per stage in the next part.
