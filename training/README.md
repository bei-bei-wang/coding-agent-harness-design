# 4-Stage Post-Training Curriculum

How we trained an 8B open-source model into a tool-calling Agent that surpassed closed-source frontier models, for a B2B client's bid-response system.

| Part | Topic | Key Result |
|------|-------|------------|
| [Part 1](part1-data-engineering.md) | Data Engineering — building an agent training set from scratch | 55k SFT + 20k DPO trajectories via 3 parallel data paths |
| [Part 2](part2-four-stage-curriculum.md) | Four-Stage Curriculum Training (SFT → DPO → ODPO → GRPO) | Held-out new-format F1: 0.71 → 0.84 |
| [Part 3](part3-reward-function.md) | Reward Function — three iterations | ECE 0.183 → 0.034; near-miss rate 12.4% → 2.8% |
| [Part 4](part4-abstention-confidence-routing.md) | Abstention + Confidence Routing | 90/8/2 routing; ~15x cost reduction vs pure frontier API |
