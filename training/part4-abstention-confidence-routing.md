# Part 4 — Teaching the Model to Say "I Don't Know" + Confidence Routing

The first three posts covered business background + data, four-stage curriculum learning, and reward function iteration. This post is about how to make the model dare to say "I don't know."

This is the more engineering-heavy part, because abstention is what decides whether you can ship to production.

## 1. Why prompting can't save abstention

When initially using the closed-source frontier model, I tried solving this via prompt engineering — prompts in the system message — but it didn't work well. Roughly the data:

| Prompt strategy | Abstention rate | Abstention reasonableness* |
|---|---|---|
| Baseline (no instruction) | 0.4% | — |
| "If unsure, say unknown" | 1.1% | 31% |
| "Be very cautious. Say unknown if any doubt." | 4.8% | 45% |
| "Penalty for wrong answer is 100×. Say unknown if conf < 0.9" | 0.6% | — |

*Abstention reasonableness = of abstention samples, share that "really shouldn't be answered."

Especially the last row: explicitly telling the model "wrong answer costs 100× more than right," logically the agent should abstain wildly. But abstention rate actually went down.

From a prompt-engineering perspective, I thought maybe I wasn't writing it severely enough, so I had an AI assistant help me change wording, add few-shot examples, use chain-of-thought to let the model first evaluate its own confidence. All these combinations had abstention rates hovering between 0.5%–5%, and abstention reasonableness was consistently below 50% — meaning even when it did abstain, half the cases were ones it could've answered, and only the other half were ones it really didn't know.

So I analyzed: this is a training-distribution problem, not something fixable at inference time.

The general-purpose SFT/RLHF stage almost never rewards "I don't know." Human annotators seeing the model say "unknown" instinctively give low scores — feels like the model is being lazy, dodging. This bias gets deeply internalized through several rounds of RLHF. The model, seeing any query, has a prior bias toward "I must give an answer."

Prompts are in-context steering — they don't change the model's prior distribution. Even when context says so, at the token-probability level the model still suppresses "I don't know" logits hard.

To solve abstention, we ended up with a three-layer system: **training layer** (teach the model the abstain action), **confidence layer** (use sampling consistency to give a reliable external signal), and **retry layer** (rescue cases that were falsely abstained). Unpacking each below.

## 2. Layer 1: Construct training data on the knowledge boundary

The idea borrows from R-Tuning (Zhang et al., NAACL 2024). The original paper distinguishes willing/unwilling sets by comparing model predictions with ground truth (i.e., "this question — model got it right → willing, got it wrong → unwilling"). We made an engineering improvement — using 24 diverse samples voting to determine the boundary, more robust than single-shot right/wrong, and more accurate for long-tail queries. The core idea is the same: to teach the model to abstain, you need to tell it which questions it knows and which it doesn't.

R-Tuning is the *last* step in the training pipeline — first do all SFT, DPO, GRPO, get the model to its limit, *then* probe the "still doesn't know" residual cases and teach abstention on those.

Note "*itself*" — this is the key. Below.

### Probing the model's knowledge boundary

Data source is the labeled batch from Part 1 — 50k (query, ground_truth) golden data (bid-spec field extraction task). For each query, have the fully-trained-pipeline model generate 24 times (8 prompt templates × 3 temperature samples), then see how many were correct:

```
24 samples, ≥20 correct  →  "knows"     (model really knows)
24 samples,  ≤4 correct  →  "unknown"   (model really doesn't)
Others                  →  "ambiguous" (discarded, not used in training)
```

Logic for discarding the middle band: ambiguous samples are inherently noisy — model has ~50% chance of being correct; forcing a "knows" or "unknown" label introduces contradictory gradients. I initially kept the middle band; training loss was very noisy; removing it stabilized training.

Next, construct SFT data:

- **knows samples:** target is the normal answer, keep the model confident.
- **unknown samples:** target is an abstention template like "I don't have reliable information about this. Confidence: 0.2"

Then mix with Stage 1 SFT data at 1:4 and redo a round of SFT. Flow: run the full pipeline to get a model → use that model for 24-shot boundary detection to generate R-Tuning data → redo SFT from scratch (mixed with R-Tuning data) → continue subsequent DPO/GRPO. SFT itself is just a training method, not limited to "learning knowledge" — knows samples teach answering, unknown samples teach abstaining, trained together.

### Fixing over-abstention

Training only with the above data, we found a new problem: the model learned a lazy strategy — abstain whenever a query looks complex or term-heavy. This is another form of over-abstention; the model uses abstention to avoid difficulty.

**First attempt: real-document splicing (limited effect)**

The most intuitive idea is to add hard negatives — pick queries from Part 1 golden data the model definitely knows, swap context for harder versions, force the model to stay confident in "hard but doable" environments.

Concretely, splicing from the bid-document corpus:

- **Cross-document grafting:** find tables of the same field from other bids (e.g., another project's "SF6 rated pressure"), splice into adjacent pages of the current document for distraction
- **Cross-page splitting:** rule-based script truncates a complete table mid-way to two pages, simulating real-bid pagination
- **Filtering:** after splicing, have the model run; keep only "hard but still answerable correctly" samples

This had effect, over-abstention dropped some, but not enough — because it treats symptoms not the cause. The reason the model "abstains on complex" isn't that it hasn't seen complex documents, but that the R-Tuning training data itself has bias: complex queries are naturally harder to answer correctly, so unknown samples are disproportionately complex. The model didn't learn "abstain when uncertain"; it learned "abstain when *it looks* complex."

**Second attempt: fix sampling strategy (root cause)**

The fundamental fix is to eliminate complexity bias in R-Tuning data. Method: bucket samples by document complexity (page count, table density, term frequency) into 5 buckets, control knows:unknown ratio to 4:1 within each bucket. This means upsampling knows / downsampling unknown in the high-complexity bucket, and vice versa in the low-complexity bucket.

This had much greater effect; the model no longer equates "complex" with "I don't know." We use both methods together: first fix sampling strategy to eliminate bias (main contributor), then add a small amount of document-splicing hard negatives for consolidation.

After fixing, Layer 1's final effect:

| Metric | Without R-Tuning | With R-Tuning |
|---|---|---|
| Abstention rate when really doesn't know | 12% | 73% |
| False-abstention rate when actually can answer | 0.4% | 3.2% |

12% → 73% is a big lift, but the cost is 3.2% over-abstention; so we need a deeper layer of guardrail.

## 3. Layer 2: Replace single-point confidence with sampling consistency

Layer 1 taught the model the abstention *action*, but production still needs an external signal to judge whether each answer is trustworthy — this signal drives routing (direct accept / fallback to large model / human review). The `conf: 0.92` the model writes in its answer can't be trusted, because it's generated text, not a calibrated probability. We need to compute a reliable confidence independently at the system layer.

The most intuitive method is **sequence-probability confidence** — when generating an answer, take the mean of per-token log-probability, exponentiate (i.e., length-normalized sequence probability), get a 0–1 confidence score. But empirically this number is extremely unreliable on long-tail queries.

### Logit confidence's fundamental problem

A real example. Model samples a borderline query 8 times, each producing a confident-looking answer:

```
Sample 1: "Threshold voltage"   (logit_conf = 0.85)
Sample 2: "Reference voltage"   (logit_conf = 0.78)
Sample 3: "Threshold voltage"   (logit_conf = 0.82)
Sample 4: "Threshold voltage"   (logit_conf = 0.91)
Sample 5: "Voltage threshold"   (logit_conf = 0.72)
Sample 6: "Threshold voltage"   (logit_conf = 0.88)
Sample 7: "Reference voltage"   (logit_conf = 0.81)
Sample 8: "Threshold voltage"   (logit_conf = 0.86)
```

Each sample looks confident (avg 0.83). But 8 samples produced 3 different answers — this is clearly a borderline case that should be abstained.

Logit confidence measures how confident the model is *along one decoding path*; it doesn't tell you how stable the model's *overall view* is.

### Sampling consistency (engineering variant of Self-Consistency)

The core idea borrows from Self-Consistency (Wang et al., ICLR 2023) — multi-sample majority voting. The original method targets reasoning tasks with unique correct answers (math/QA), using exact-match for majority voting. Our task is open-text extraction; can't compare strings directly, so we use **SBERT semantic clustering for "soft voting"**: sample each query 8 times, encode answers, cluster, look at largest cluster's share.

The key question is no longer "how big a probability did the model output," but "across multiple independent samples, does the model agree with itself." This is a more robust signal — if 7 out of 8 give semantically the same answer, it really knows; if 8 samples produce 4 clusters, it doesn't.

### Pitfall: SBERT's semantic resolution isn't enough

The first version of clustering threw 8 answers at SBERT directly; on spot-checks we found a batch of cases that should be low-confidence all showing inflated confidence. Root cause was kind of funny: the model's typical wavering on borderline cases is "grabbed the wrong row" — the table has both "SF6 rated pressure 0.5MPa" and "SF6 test pressure 0.6MPa," 8 samples picked the former a few times and the latter a few times. This wavering is exactly the signal sampling consistency should catch. But in general semantic space, these two answers are too "similar" — both describe pressure parameters of the same equipment, same sentence structure, only one modifier different, cosine similarity 0.94. SBERT isn't wrong — by general semantics they're highly related; we were wrong to use general similarity for business-level row-precise distinctions. The two answers easily cleared the 0.85 clustering threshold, got merged into one cluster, confidence pinned to the max. The case that should most expose wavering looked the most confident instead.

The fix upgrades voting into three steps, and along the way leverages the extraction task's natural advantage of "answers must come from source text":

- **Grounding filter before voting:** for each sample, normalize answer (number + unit), then locate in the retrieved source chunk. Hallucinations that can't be located are dropped, not voted.
- **Compare structured fields by "param name + value" separately:** after normalizing param name, they must match; numbers after normalization must have relative error <1%; both conditions must hold for same-cluster — "rated pressure 0.5MPa" and "test pressure 0.6MPa" honestly split into two clusters.
- **Free text still uses SBERT:** open text like model number, material description still uses semantic clustering.

Grounding filter is nearly free (one string match); it intercepts "answer not even in document" hallucinations before voting. Split-field comparison re-exposes "grabbed wrong row" wavering — both values really exist in the source, grounding can't catch it, only inter-sample inconsistency exposes it; this is the real value of 8 samples.

### Calibration effect

Calibration is measured with **ECE (Expected Calibration Error)** — ideally, when confidence is 80%, actual accuracy should be 80%.

| Confidence source | ECE |
|---|---|
| Single-sample logit confidence | 0.183 |
| 8-sample sampling consistency | 0.041 |

0.183 → 0.041 is a qualitative change. ECE measures "how much the confidence delivers on its promise" — ideal confidence is: model says 80% confident, actual accuracy is 80%. Lower ECE = better match between what's said and what's done. 0.183 means avg deviation 18 percentage points (e.g., model says "80% confident," actually only 60% correct, 20pp off — severely inflated); 0.041 means avg only 4pp off (says 80%, actually 78%, basically trustworthy).

The ECE 0.034 mentioned in Part 3 is the Calibration Head's overall performance on full test set, looks even better than sampling consistency's 0.041 — but that's because most queries fall at the two ends of "very sure it knows" or "very sure it doesn't," and the Head is genuinely accurate in those regions (says 95% when actually 93%, says 10% when actually 12%). The problem is the middle zone: queries with confidence in 0.4–0.7, Head's error is up to 0.12 (says "60% confident" when actual accuracy could be 48% or as high as 72%) — basically no reference value. 8-sample consistency's error in this region is only 0.04, much more trustworthy. So our strategy: **trust the Head at the ends (cheap), trust sampling in the middle (expensive but accurate)**.

### Inference cost compromise

8 samples + clustering isn't cheap; per-query inference cost looks ×8 — but in practice vLLM's `n=8` parameter shares prefix KV cache across the 8 samples; actual extra overhead is ~2× not 8×. Our compromise: a 2-layer MLP on top of the 8B model's last layer hidden state (i.e., the Calibration Head, training labels are 8-sample-consistency confidence values, trained jointly with Part 3's RM) — gives a rough confidence at nearly zero cost during each forward pass. Only when this rough confidence falls in the borderline range (∈ [0.4, 0.7]) do we trigger full 8-sample sampling.

Production trigger rate is ~11%. Counting Calibration Head inference, 8 samples on triggered queries (~2× extra per sample after KV cache sharing), and clustering compute — end-to-end inference latency goes up ~20%, throughput drops ~15%, acceptable.

Final two-threshold relationship: Calibration Head's coarse-screen range [0.4, 0.7] decides "trigger 8-sampling or not"; Section 5's routing thresholds 0.85/0.5 decide "final answer takes which path." For 89% of queries (coarse-screen confidence outside [0.4, 0.7], i.e., very sure knows or doesn't), Calibration Head score routes directly, no sampling triggered; for the 11% in the borderline range, 8-sample result replaces the Head score before routing.

## 4. Layer 3: Give abstention a retry chance

At this point, abstention unreasonableness is still 22% (i.e., of remaining abstentions, ~1/5 are still answerable). These cases share a pattern: the model can actually answer correctly, but confidence is suppressed by surface features — strange query wording, noisy retrieved context.

Borrowing from ReCoVERR (Dhuliawala et al., original method for VQA's "after-abstain go find evidence"), we adapted it for text. Whenever the model abstains, trigger a "retry" flow. Note: retry happens *before* the routing decision — if retry overturns abstention, the answer re-enters routing scoring; it doesn't go straight to human queue.

Retry flow logic:

```python
if first_pass.action == "abstain":
    # Step 1: force model to produce a hypothesis answer
    hypothesis = model.generate(query + "Even if uncertain, what's your best guess?")

    # Step 2: do targeted evidence retrieval around the hypothesis
    evidence = search_evidence(hypothesis)  # different retriever strategy
    evidence += lookup_taxonomy(extract_keywords(hypothesis))

    # Step 3: feed evidence back, judge again
    final = model.generate(query + evidence)

    if final.has_strong_support(threshold=0.85):
        return final.answer, confidence=0.7  # overturn abstention, but conservative 0.7
        # 0.7 falls in fallback range → triggers closed-source review;
        # retry answers are not directly accepted
    else:
        return abstain  # keep abstention, route to human
```

Step 1's key is forcing the model to produce a hypothesis — bypassing its "abstention impulse" to extract the candidate it actually has in mind. Step 2 uses this hypothesis as anchor for evidence retrieval, more targeted than first-pass retrieval with the original query. Step 3 lets the model rejudge with evidence.

This flow has confirmation-bias risk: targeted retrieval may find evidence supporting a wrong hypothesis. Safety net: retry-overturn confidence is capped at 0.7 (not above 0.85), must go through closed-source review, and review uses original query + original document, no retry-targeted evidence. Empirically, retry-overturn false-positive rate is ~8%, after closed-source review drops to 2%.

Retry brings abstention-unreasonableness from 22% → 18% (absolute 4pp, relative ~18%); the remaining are truly boundary cases routed to humans.

### Three-layer combined effect

The table below measures "of abstentions, how many are unreasonable" — i.e., false abstention / total abstention (200 spot-checks per stage, 95% CI ±5-7pp; trends reliable, exact numbers fluctuate). Note this differs from Section 2's "false-abstention rate 3.2%": 3.2% measures "of all answerable queries, share falsely abstained."

| Stage | Abstention-unreasonableness (false abstention / total abstention) |
|---|---|
| Start (V2 abstain strategy, see Part 3) | 63% |
| + Layer 1 (R-Tuning) | 32% |
| + Layer 2 (sampling consistency) | 22% |
| + Layer 3 (retry) | 18% |

63% → 18%: the vast majority of remaining abstentions are reasonable — the 18% are truly hard cases that frontier models can't answer accurately either.

The three-layer abstention system teaches the model when to say "I don't know." Next question: how does production use this signal to route requests?

## 5. Deployment: confidence routing

### Three-tier routing: 90% / 8% / 2%

Deployment's core is confidence routing. Each request first goes through the 8B to get an answer, then the Calibration Head outputs a confidence score, and the score routes to one of three tiers:

- **confidence > 0.85 (~90% of requests):** directly accept 8B answer, no review
- **0.5 < confidence ≤ 0.85 (~8%):** fallback to closed-source frontier for these low-confidence steps
- **confidence ≤ 0.5 (~2%):** route to human review queue

The 0.85 threshold isn't pulled out of thin air — on the validation set (5k from Part 1 golden data), we swept 0.70–0.95 thresholds: 0.85 is the inflection point, acceptance rate 90%, accepted-case accuracy still 0.93, overall F1 0.89 (computed as: F1 for accepted queries using 8B output, plus measured post-fallback/human accuracy of 0.95 for rejected, weighted). Relaxing threshold beyond gives little acceptance gain but visible accuracy drop; tightening sends lots of queries to fallback — cost up, F1 barely moves.

The overall F1 0.89 is language-weighted. Low-resource languages (Vietnamese, German, ~2k training samples each) underperform — Vietnamese F1 ~0.78 vs English 0.91. This is a training-data-volume issue, not a methodology flaw. Production routes thresholds by language, so low-resource languages send more requests to closed-source fallback, and client-perceived end-to-end accuracy still maintains ≥0.91.

## Series wrap-up: the four most important lessons

That's the end of the series. Looking back at these four parts, if you can only take away four lessons:

**1. The frontier model isn't the endgame, it's the starting point.** The closed-source frontier can solve the problem, but pure API calls have a high marginal cost that prevents the system from scaling. A specialized domain 8B isn't a performance compromise — it's an engineering necessity. Treat the frontier model as an "annotator," use it to produce data to train your own model, and let the frontier model only backstop the 8% boundary cases.

**2. Data > Algorithms > Compute.** During this work, we changed Loss, tuned curriculum-learning parameters, rewrote the reward function — but the biggest payoffs came from data changes: multi-path tool-call trajectories (Part 1), usefulness-based data filtering (Part 2), R-Tuning knowledge boundaries, hard negatives. Algorithms cut the cake evenly; data decides how big the cake is.

**3. Abstention and confidence must be solved in training, not at inference.** Prompts don't change model priors; logit confidence is unreliable. You have to use R-Tuning data to teach the model knowledge boundaries, and sampling consistency to replace single-point confidence. This isn't nice-to-have — it's the red line for industrial systems to ship.

**4. Deployment engineering is as valuable as training.** Compared to the original "everything goes to frontier API" baseline, deployment optimizations stacked together reduce end-to-end per-query cost by ~15×. vLLM prefix caching and confidence-routing threshold calibration aren't sexy individually, but removing any link brings cost right back. No matter how well you train, if deployment doesn't keep up, it's as if you didn't train.
