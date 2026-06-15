# Part 3 — Reward Function: Three Iterations

This is the 3rd post in the series. The first two covered data prep and four-stage curriculum learning (SFT→DPO→ODPO→GRPO). This one is about the reward function, which we iterated through three versions — each one revised after production exposed new problems.

**Core conclusion:** the reward function isn't a math problem, it's a product problem — each version exposed a different reward-hacking mode.

A piece of context: the three reward versions mainly serve different training stages. V1 was used in early DPO; V2 was used in DPO + RM filtering; V3 (5-head RM + GenRM) was used in ODPO and GRPO stages.

## V1: Binary reward baseline

### Design

V1 is the baseline: simplest signal to get the whole training pipeline running, then improve based on failure modes. Correct +1, wrong 0, used to construct DPO winner/loser pairs.

After pipeline ran, offline F1 went 0.71 → 0.78, baseline established. Then we analyzed bottlenecks based on actual results.

### Problem 1: Near-miss errors (found the right region, grabbed the wrong row)

I found **12.4%** of errors were a particular pattern: the model found the right table region but picked an adjacent row's field.

```
Spec table original (adjacent rows):
  SF6 X-parameter    x MPa
  SF6 Y-parameter    y MPa

GT:    field = "SF6 X-parameter", value = "x MPa"
Model: field = "SF6 Y-parameter", value = "y MPa"  ← wrong: took adjacent row
```

In production, this kind of error is just as useless as completely wrong, but from a learning standpoint, it's much closer to correct than "answered wildly" — the model already localized to the right region and only got the last step wrong. The problem: binary reward can't see this difference:

| Error type | Share | V1 reward |
|---|---|---|
| Near-miss (right region, wrong row) | 12.4% | 0 |
| Completely wrong (cross-section, off-topic) | 8.7% | 0 |

The 12.4% near-miss rate wouldn't budge regardless of tuning β, learning rate, or adding data. Reason: DPO loss only distinguishes winner vs loser; all "wrong" trajectories collapse into an undifferentiated loser set. The model learns "stay away from losers," but the structure within losers (slightly wrong vs very wrong) is invisible.

### Problem 2: Overconfidence

Recall dropped from pre-training 0.83 to 0.79, while error rate for answers with confidence ≥ 0.95 climbed from 8.2% to 15.6%. Both happening simultaneously means the model isn't becoming more conservative — it's becoming **confidently wrong**.

Cause: baseline reward had no mechanism to penalize "confidently wrong" — wrong is just 0, can't go lower. High-confidence correct trajectories got reinforced uniformly (reward=1); the shortcut the model learned is to mark every answer with high confidence.

### Problem 3: Entropy cliff in logs

Token-level entropy showed a sudden drop at step 600 (0.9 → 0.3 nats); the model's answers collapsed to a few template phrases. This is policy entropy collapse under sparse 0/1 signals: once a narrow path that reliably scores 1 is found, binary reward has no power to push it away.

### V1 summary

Binary signals can't encode "how wrong." For tasks needing fine-grained correction, binary reward is the bottleneck.

## V2: Three-tier reward + abstain option

### Design

Encode the *structure* of wrong into the reward:

```python
def reward_v2(trajectory, ground_truth):
    final = trajectory.final_answer
    if final.action == "abstain":
        return 0.8
    if exact_match(final, ground_truth):
        return 1.0
    if same_section(final, ground_truth):
        return 0.5
    if same_sheet(final, ground_truth):
        return 0.3
    return 0.0
```

Added an **abstain** action with reward 0.8. Across the full fill-in pipeline, missing a field doesn't cost much more than getting one wrong — we have a human-fallback step, but a wrong answer that ships to the client causes real problems.

### Initial effect

| Metric | V1 | V2 |
|---|---|---|
| Strict F1 | 0.78 | 0.84 |
| Near-miss rate | 12.4% | 6.1% |
| High-confidence error rate | 15.6% | 5.3% |

### Problem: over-abstention

After testing V2 in production for a while, the abstain rate shot from 0.4% to **15.3%**. Spot-check 200 abstain trajectories: 63% were cases the model could clearly have answered correctly but chose to abstain.

Cause: even accounting for the near-miss tier (0.5), for a question the model is ~70% sure about, the expected value of answering is roughly 0.70–0.80 (depending on error distribution), while abstain is a guaranteed 0.80 with zero variance. PPO/DPO optimization inherently prefers low-variance trajectories — variance means unstable gradient direction, and the optimizer drifts away from those regions. Result: abstain becomes a stable high-reward attractor. The model gamed the mechanism: abstain on everything <90% sure.

### V2 summary

The reward function is a game-theory problem. Every new action option needs you to ask: can the model game it?

## V3: Multi-dimensional reward model

After V2, we realized that summarizing "how good is this trajectory" with a single scalar is itself problematic. V3 rewrote the reward from if-else into a 1.3B scoring model with 5 heads.

### Fix 1: Conditional abstention

```python
if action == "abstain":
    if model_could_have_answered(trajectory):
        reward = -0.6    # could have answered but abstained, penalize
    else:
        reward = +0.8    # really didn't know, reward
```

Judging "could have answered": sample 8 trajectories on the same input — if ≥5 got it right, label as "model could answer." This judgment is done offline during RM training, not at inference.

### Fix 2: Evidence weighting

V2 only looks at final_answer; V3 also checks whether the trajectory has tool returns supporting the answer — if the model guessed right without evidence, the Faithfulness Head pulls reward down. Concretely: use NLI to check whether final_answer is entailed by some text returned by a tool in the trajectory; entailment score < 0.5 means "no evidence support."

### Fix 3: Hard pair filtering

```python
hard_pairs = [p for p in pairs if 0.15 < p.score_diff < 0.7]
```

Keep only pairs where winner/loser score difference is in a reasonable range. <0.15 means the two trajectories are nearly identical in quality — the model can't learn meaningful preference signal; >0.7 means loser is too bad (usually format collapse or completely off-topic) — these "easy questions" don't provide gradient information. Data shrunk from 12k pairs to 7k, but each pair is informative enough.

### 5-head RM

| Head | What it scores | Training signal |
|---|---|---|
| Semantic Fit | Answer semantic closeness | Annotated data supervision |
| Unit Compatibility | Unit match | Rules + 1k human verification |
| Section Relevance | Whether answer's location is in correct section | Document structure rules |
| Confidence Calibration | Whether confidence aligns with correctness | Per-bin calibration labels |
| Evidence Citation | Whether citations actually exist | NLI model + human sampling |

5 heads share a backbone, trained jointly via multi-task (~30k samples with 5-dimensional labels). Final reward: a 2-layer MLP outputs 5-dim softmax weights based on task-type embedding, dynamically aggregating head scores. After every reward-version upgrade, policy retrains subsequent stages from SFT checkpoint, no continual training. Reason: if you continue from V2's policy, the model has internalized "uncertain → abstain"; even if V3 reward penalizes false-abstain, old habits need many gradient steps to correct — better to learn fresh from a clean starting point.

### GenRM: generative verifier

The 5-head RM is hackable — the model learns to write "sounds plausible" thoughts that fool the Faithfulness Head. We added an independent 8B model as second opinion:

```
GenRM input:  full trajectory
GenRM output: {"verdict": "FAIL",
               "reason": "Step 3 mentions IEC 60664 but no tool call references
                         that source. This is a hallucination."}
```

When GenRM says FAIL, reward is truncated to a negative value (-1.0) regardless of how high 5-head scored. GenRM isn't run on every query online — only triggered when RM score is in a borderline range, controlled by cache + selective gating.

In the GRPO stage, GenRM also handles step-level scoring: looking at the full trajectory in hindsight, score each step (which step was critical, which was a useless detour). GRPO uses this per-step score for credit assignment — critical-step tokens get higher weight, useless-detour tokens close to zero. This is post-hoc attribution, not strict process reward (per-step rollout), but engineering-wise sufficient and cost-controllable.

### Hard negatives

The RM training data includes 20k minimal-edit adversarial negatives (borrowing the minimal-revision idea from CLAIR): take a correct trajectory, make the smallest change to make it wrong.

```
Correct: conf: 0.92 → right
Negative: conf: 0.99 → over-claim, should be penalized (only changed this number)
```

6 strategy types: confidence raised/lowered, unit swap, field-name near-neighbor substitution, missing evidence query, citing nonexistent source. This makes the Calibration Head extremely sensitive to subtle confidence differences.

### V3 results

| Metric | V1 | V2 | V3 |
|---|---|---|---|
| Strict F1 | 0.78 | 0.84 | 0.89 |
| Near-miss rate | 12.4% | 6.1% | 2.8% |
| Abstention rate | — | 15.3% | 5.7% |
| Abstention reasonableness | — | 37% | 89% |
| ECE | 0.183 | 0.097 | 0.034 |

(Abstention reasonableness = of 200 spot-checked abstains, share that "really shouldn't be answered"; V1 had no abstain action.)

V3 is the first version where all metrics improved simultaneously. ECE 0.034 means when the model says "90% confident" it really has ~90% chance of being right — downstream confidence routing becomes meaningful.

## Retrospective:

1. **Monitoring must include "near-miss rate."** F1 going up doesn't mean hard cases are progressing. This is an early warning.

2. **Abstain must be paired with false-abstention detection from day one.** Any design that lets the model "earn reward without solving the problem" needs a counter-mechanism to plug that path.

3. **One scalar can't describe a complex trajectory's quality.** Multi-dimensional independent evaluation is necessary.

4. **RM must be paired with GenRM.** Discriminative RMs are hackable; a generative verifier is the necessary "second review." Inference cost is amortized via selective triggering + cache.

## Next post (last one)

Explains how the abstain action coordinates with confidence routing in production (90/8/2 routing).
