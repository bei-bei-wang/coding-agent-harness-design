# Part 2 — Four-Stage Curriculum Training

This is the second post in the series. What we built for the client is an AI bid-response system, parameter-matching Agent: client gets product spec sheets (PDF/Excel/Word/JSON), with hundreds to thousands of rows of technical-parameter fields, e.g., "rated voltage Ur = 6.8V". The Agent extracts row by row, normalizes, matches to the quotation template. Every client's format differs, so the model always faces unseen layouts.

Core goal is swapping the Agent's base from closed-source frontier to 8B open-source Qwen, to cut cost. Part 1 (data engineering) covered where the 55k SFT + 20k DPO came from; this post focuses on training: how four-stage progressive training pushed held-out new-format F1 from **0.71 → 0.84**, and how GRPO v1 produced tool-call collapse.

But first, the pitfall I stepped in. Training 55k SFT + 20k DPO/rejection together, loss-weighted mixed, one run done — concrete numbers:

| Metric | Pure SFT (baseline) | SFT + DPO mixed |
|---|---|---|
| Easy-case F1 | 0.79 | 0.85 |
| Hard-case F1 (cross-lingual, unit conversion, abbreviation disambiguation) | 0.76 | 0.71 |
| Tool-call valid rate | 0.81 | 0.78 |
| Hallucinated abbr rate | 14.2% | 19.8% |

Easy cases up 6 points, but hard cases **5 points worse than pure SFT**.

**Root cause:** DPO on a weak base amplifies initial policy bias. DPO essentially pushes winner up, pulls loser down. If the base doesn't even know how to produce the winner action (low log-prob), it can't pull up — probability gets squeezed into a third direction: a worse shortcut.

Concrete example: the initial 8B tends to match "rated voltage" to "Reference voltage" (lexically close); the DPO winner is "Rated voltage". After mixed training, the model didn't learn correct semantic matching — it learned to **skip abbreviation disambiguation entirely** and directly call `ask_layout_worker` as fallback: outsourcing what it's bad at. Reward looks higher, actually degraded.

Lesson: if you have DPO pairs to use, first ask — is the base model's perplexity on the winner trajectory already high? If yes, the base hasn't learned that action pattern yet; DPO will just pull randomly. **The correct order is SFT to "can do but does poorly," then DPO to "does precisely."** So I trained in stages.

## Stage 1: Imitate

Goal: reproduce the closed-source frontier model's basic action patterns in-distribution. Training framework: Axolotl (most mature multi-turn tool-calling support); later Stage 2/3 use TRL DPOTrainer, Stage 4 uses OpenRLHF. For the first 3 stages, at the end of each stage merge LoRA into base and open a new adapter; Stage 4 switches to full-parameter.

**Data:** 40k Path A trajectories (post-usefulness-filter, high quality), 6 languages.

**Method:** Qwen3-8B-Base + LoRA SFT (r=16, alpha=32), lr=2e-5, 3 epochs. Key: **loss mask must mask out all tool observations** — without masking, the model tries to predict OCR output (essentially random); with mask, F1 up 4 points.

**Eval setup:** Field-Classify F1 = field-level exact-match micro-F1. All stages share a 2,400-sample frozen eval set (6 languages × 3 difficulty tiers).

| Metric | Value |
|---|---|
| Field-Classify F1 | 0.71 |
| Tool-call valid rate | 0.83 |
| Hallucinated abbr rate | 18.3% |

Stage 1 is just to get the flow running. 18.3% hallucination is expected; later stages solve it.

A tip: if you see "too good" metrics at this kind of stage (very high F1, very low hallucination), be wary — usually means the eval set's distribution is too close to training, not really testing generalization. Our eval set is fully deduplicated from training data and deliberately difficulty-stratified, so 0.71 is the real number.

## Stage 2: Explore

Goal: handle hard cases — cross-lingual field names, unit conversion, abbreviation disambiguation.

**Data:** 15k Path B (DFSDT multi-path, different paths solving the same problem — see Part 1) + 5k easy DPO pairs (loser must be clearly wrong: wrong tool/parameter hallucination/abstain laziness).

Two tricks:

1. **Focal loss:** downweight high-confidence tokens with γ=2.0, focusing gradients on tokens the model is still uncertain about. At γ=2, p>0.9 tokens have weight crushed to 1% — noticeable effect. I tested γ ∈ {1, 1.5, 2, 3}: γ=1 unimpressive; γ=3 ignores "consolidation" too much, degrading Stage 1 (easy-case F1 dropped 2pts); γ=2 best gain on hard cases without harming easy cases.

2. **Only the cleanest DPO pairs:** filter conditions — loser ground-truth match < 0.3, winner/loser prefix clearly diverges. Final filter yielded 5k pairs; the remaining 7k complex pairs saved for Stage 3.

Stage 2 key hyperparams: focal SFT lr=1e-5 (half of Stage 1), epochs=2; DPO beta=0.1, lr=5e-7 (1e-6 collapsed training, 2e-7 didn't move), epochs=1, ref_model=Stage 1 merged checkpoint.

| Metric | Stage 1 | Stage 2 |
|---|---|---|
| Field-Classify F1 | 0.71 | 0.83 |
| Tool-call valid rate | 0.83 | 0.94 |
| Hallucinated abbr rate | 18.3% | 7.2% |
| Avg tool calls | 8.1 | 6.9 |

F1 up 12 points, hallucination cut 60%. DFSDT multi-path data played the key role: model no longer memorizes one call order, learned multiple reasonable strategies for the same type of problem. Tool-call valid rate 0.83→0.94 shows first-pass DPO successfully cleared "calling nonexistent tools" type errors.

But 7.2% hallucination is still too high (client requires <3%); need to keep pushing.

## Stage 3: Self-Improve

Goal: find the Stage 2 model's own blind spots.

The previous two stages used externally generated data (Path A from closed-source frontier; Path B from DFSDT expanded on closed-source frontier). After Stage 2 the model has its own capability distribution; its blind spots don't overlap with the closed-source frontier's. Continuing to train on frontier data just repeats waste.

So we switch to **near-on-policy**:

- Prepare 20k inputs Stage 2 hasn't seen (from later production traffic, deliberately weighted toward new languages/formats)
- For each input, sample 4 trajectories with Stage 2 model (temperature=0.7)
- Score with the reward model: score>0.85 enters SFT (~10k); score<0.3 paired with high-scoring same-input for DPO (~7k)

Key improvement: **ODPO** (DPO with margin), margin from RM score difference. Large-margin pairs get stronger gradient signal. beta from 0.1 to 0.05 (with on-policy data, KL constraint should be looser); lr to 2e-7. I tested three points: beta=0.1 barely moved, beta=0.01 collapsed, 0.05 just right.

| Metric | Stage 2 | Stage 3 | Closed-source frontier |
|---|---|---|---|
| Field-Classify F1 | 0.83 | 0.89 | 0.91 |
| Tool-call valid rate | 0.94 | 0.98 | 0.96 |
| Hallucinated abbr rate | 7.2% | 2.1% | 1.8% |
| Avg tool calls | 6.9 | 5.2 | 6.4 |

F1 0.89 vs frontier 0.91, 2 points off.

## Stage 4: GRPO — let the model explore new strategies

Stage 3's DPO has limited exploration; generalization isn't enough. Since every client's and every document's format differs in our setup, **generalization is the system's core metric**.

Stage 4 uses GRPO for online RL, reward from real tool-execution feedback (tools are really executed during rollout, hitting a production KB read replica), escaping teacher-trajectory distribution limits. GRPO idea: K=8 samples mutually serve as baseline, no critic network needed.

But the first version failed. v1 and v2 have identical hyperparams; only reward structure and gradient masking changed, so collapse attribution is clean.

### v1 failure: tool-call collapse

Used outcome reward directly to train GRPO; reward curve rose normally, but held-out eval F1 dropped from **0.76 to 0.71** (training-covered formats barely changed).

Diagnosis: mean response length dropped from 180 → 70 tokens within 50 steps — the model gave up calling tools and started guessing. Tool calls on new formats dropped from 3.2 → 1.8. Later I added mean response length to the must-watch dashboard — it's possibly the fastest collapse early-warning signal for agent tasks, trending visibly ~100 steps before F1.

Cause: GRPO's token-level loss uses 1/|o| for length normalization; each token in a short trajectory gets higher advantage weight (length bias discussed in Dr.GRPO). Outcome reward has no signal for "sufficient tool use" — short trajectories naturally win.

Intuition:

```
K=8 samples:
  traj_A: 4 tools called, correct, reward=0.88
  traj_B: 1 tool called, guessed correct, reward=0.85
  traj_C: 5 tools called, off-track, wrong, reward=0.31

After group normalization, A's and B's advantages are close (rewards close),
but B is shorter → 1/|o_B| larger → each token reinforced more strongly.
Result: policy pushed toward "fewer tools, more guessing."
```

### v2 fix: process reward + gradient masking

**Gradient masking:** backprop only on assistant tokens; mask observation tokens — they're not policy-generated, computing policy gradient on them is mathematically ill-defined.

**Step-level process reward:** GenRM scores each tool call (did it return a useful chunk?). Denominator uses `max(actual_steps, 3)` to penalize step-skipping. Final reward = 0.7×outcome + 0.3×process_reward.

This is outcome-conditioned step labeling (not strict PRM), but for tool-call steps where judgments are well-defined, it's enough. GenRM already exists; only prompt changes — zero dev cost.

v2 training config: 30k inputs (20% never-seen new formats), K=8, lr=1e-6, kl_penalty=0.03, epochs=2.

### Final results

| Metric | Stage 3 | GRPO v1 (failed) | GRPO v2 | Closed-source frontier |
|---|---|---|---|---|
| F1 (training-covered formats) | 0.89 | ~0.89 | 0.90 | 0.91 |
| F1 (held-out new formats) | 0.76 | 0.71 ↓ | 0.84 | 0.88 |
| Avg tool calls (new formats) | 3.2 | 1.8 ↓ | 3.4 | 4.1 |

Note: held-out F1 is closer to real deployment performance (every production document differs in format).

**Ablation:** remove process reward, keep only masking → held-out F1 0.79; remove masking, keep only process reward → 0.83. **Process reward is the main driver.**

**Retrospective:** doing agent RL on an already-strong SFT+DPO base, the biggest pitfall is not reward hacking or training instability — it's **outcome-only reward silently compresses tool use**. The fix is at the trajectory-structure layer (process reward + gradient masking), not the RL hyperparam layer. If you see reward rising but response length shrinking in your own agent RL project, it's almost certainly this.

## Four-stage comparison

| | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
|---|---|---|---|---|
| Data source | Frontier trajectories | DFSDT + easy DPO | Self-sampled + RM-filtered | Online sampling (incl. new formats) |
| Data volume | 40k SFT | 15k SFT + 5k DPO | 10k SFT + 7k DPO | 30k inputs × K=8 |
| Loss | Token CE | Focal SFT + DPO | Focal SFT + ODPO | GRPO + process reward |
| Learning rate | 2e-5 | 1e-5 / 5e-7 | 5e-6 / 2e-7 | 1e-6 |
| Core mechanism | Imitation | Boundary exploration | Self-adversarial | Environment exploration + step-level feedback |
| GPU-hours | 36 | 24 | 18 | 70 |
| F1 (covered formats) | 0.71 | 0.83 | 0.89 | 0.90 |
| F1 (held-out new formats) | — | — | 0.76 | 0.84 |
| Hallucination | 18.3% | 7.2% | 2.1% | 1.8% |
| Avg tool calls (new formats) | — | — | 3.2 | 3.4 |

**Three key takeaways:**

1. **SFT → DPO → RL cannot skip steps.** SFT builds foundation, DPO learns preference, RL learns exploration.
2. **Agent RL's reward must cover every behavioral layer.** Only looking at final answer, the model takes shortcuts and skips tool calls. Process reward reinforces the reasoning process.
3. **RL's core value is format generalization.** DPO maxes out held-out F1 at 0.76; GRPO + process reward pulls to 0.84. Those 8 points come from "the model learns to keep grounding via tools even in unfamiliar formats."

Based on this project's experience, my training self-check list:

- Before turning DPO on, is the base's perplexity on winner trajectories low enough? (If not → DPO pulls randomly)
- Does SFT loss mask tool observations? (If not → accuracy drops)
- Is GRPO's mean response length shrinking? (Shrinking = tool-call collapse early warning)
- Does the reward only look at outcome, or cover process too? (Outcome-only → silently compresses tool use)
- Does eval contain formats never seen during training? (If not → you're testing memorization, not generalization)

## Next post preview

Walk through the reward-model training process used in Stages 3/4: from binary reward, to a three-valued reward that trained the model into over-refusal, to the final 5-head MoE RM + GenRM verifier.
