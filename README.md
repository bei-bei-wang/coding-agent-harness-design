# Coding Agent Harness Design Documentation

How we trained an 8B open-source model into a tool-calling Agent that surpassed closed-source frontier models, for a B2B client's bid-response system.

## Series Overview

| Part | Topic | Key Result |
|------|-------|------------|
| [Part 1](part1-data-engineering.md) | Data Engineering — building an agent training set from scratch | 55k SFT + 20k DPO trajectories via 3 parallel data paths |
| [Part 2](part2-four-stage-curriculum.md) | Four-Stage Curriculum Training (SFT → DPO → ODPO → GRPO) | Held-out new-format F1: 0.71 → 0.84 |
| [Part 3](part3-reward-function.md) | Reward Function — three iterations | ECE 0.183 → 0.034; near-miss rate 12.4% → 2.8% |
| [Part 4](part4-abstention-confidence-routing.md) | Abstention + Confidence Routing | 90/8/2 routing; ~15x cost reduction vs pure frontier API |

## Architecture

```
Planner Agent          (plans document processing flow)
  ├── Document Agent   (parsing various formats, layout recognition, OCR fixes)
  ├── Matcher Agent    (field extraction & matching, unit normalization) ← training target
  ├── Verifier Agent   (cross-field consistency check)                   ← training target
  ├── Compliance Agent (compliance rule checks)
  ├── Risk Agent       (quotation risk assessment)
  ├── Writer Agent     (generates response document)
  └── Curator Agent    (final formatting)
```

## Key Lessons

1. **The frontier model isn't the endgame, it's the starting point.** Use it as an "annotator" to produce training data; let it only backstop the 8% boundary cases.
2. **Data > Algorithms > Compute.** The biggest payoffs came from data changes: multi-path trajectories, usefulness-based filtering, R-Tuning knowledge boundaries, hard negatives.
3. **Abstention and confidence must be solved in training, not at inference.** Prompts don't change model priors; logit confidence is unreliable.
4. **Deployment engineering is as valuable as training.** vLLM prefix caching + confidence routing together deliver ~15x cost reduction.
