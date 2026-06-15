# agentic-trajectory-synth

A general-purpose pipeline for synthesizing agentic trajectory training data from arbitrary seed datasets. Agentic-system agnostic — bring your own seed corpus, and the pipeline synthesizes domain-appropriate tools and produces SFT / DPO / RL-ready trajectories.

This is the **upstream data-engineering layer** feeding the 4-stage post-training curriculum (SFT → DPO → on-policy ODPO → GRPO). Training details live in [`training/`](./training/) — this repo is about how the data gets made.

> **Status:** design spec + reference implementation in progress. FIREBALL is the canonical worked example; see [`docs/fireball-example.md`](./docs/fireball-example.md).

---

## Table of contents

1. [Motivation](#motivation)
2. [What you bring](#what-you-bring)
3. [What you get](#what-you-get)
4. [Pipeline overview](#pipeline-overview)
5. [The tool layer](#the-tool-layer)
6. [The three trajectory paths](#the-three-trajectory-paths)
7. [Output format](#output-format)
8. [Worked example: FIREBALL (D&D)](#worked-example-fireball-dd)
9. [Repo structure](#repo-structure)
10. [Roadmap & open questions](#roadmap--open-questions)

---

## Motivation

Agent trajectory data is the bottleneck in agentic post-training. The dominant failure mode in open Agent datasets (ToolBench, AgentInstruct, etc.) is **one teacher model, one trajectory per input, outcome-only label** — models trained on this learn brittle shortcuts that collapse on slight distribution shift.

Our prior production work (8B Qwen tool-calling Agent for B2B bidding-response) showed three structural fixes that consistently move the needle:

1. **Per-step usefulness filtering** — drop tool calls that don't actually help the final answer. Saves ~40% tool calls at inference.
2. **Multi-path search** — the same input should produce 3–5 distinct correct strategies, not one. Prevents narrow-policy collapse.
3. **Explicit failure data** — categorized failure trajectories train the reward model and abstention layer. You can't learn boundaries from successes alone.

This repo packages those three ideas into a domain-agnostic pipeline. Plug in a seed dataset; the pipeline auto-synthesizes the domain tool layer and produces all three data paths.

---

## What you bring

A **seed dataset** with two properties:

1. **Ground-truth behavior records** — human transcripts, expert demonstrations, structured logs, or anything that captures the decision → action → outcome flow.
2. **State observability** — some way to verify whether a model's action would yield the right outcome (game state, KB lookups, unit tests, rule engine, etc.).

Examples that fit:

| Seed dataset | Ground-truth records | Observability |
|---|---|---|
| **FIREBALL** (D&D actual-play) | Dialogue + commands per turn | Structured game state snapshots |
| **Bid spec extraction** | Production agent trajectories | Field-level ground-truth labels + client sign-off |
| **Code agents** | Successful PRs / commits | Unit tests, type checks, CI |
| **Customer support** | Resolved tickets | Resolution outcome + CSAT |

If you have either property but not the other, you can't use this pipeline as-is — synthesize one before starting. (E.g., for raw forum data, you'd need an LLM judge or rule engine to fill in observability.)

---

## What you get

For a typical 50k-input seed dataset, expected output scale:

- **~40k Path A trajectories** — production-quality, per-step labeled, usefulness-filtered
- **~15k Path B trajectories** — multi-path coverage on the top-3k hardest inputs
- **~12k Path C preference pairs** — winner/loser pairs for DPO
- **~8k Path C rejection samples** — independent failure trajectories, taxonomized
- **A synthesized tool registry** — domain-specific tools + general tools, ready to import

Output schema is JSON Lines, one trajectory per line, with stable keys across paths. See [Output format](#output-format).

---

## Pipeline overview

```mermaid
flowchart TD
    A[Seed Dataset<br/>e.g. FIREBALL] --> B[Schema Inference]
    B --> C[Tool Synthesis Layer]
    C --> D{Trajectory Generator}
    D --> P_A[Path A:<br/>Teacher + Usefulness Filter]
    D --> P_B[Path B:<br/>DFSDT Multi-Path Search]
    D --> P_C[Path C:<br/>Preference + Rejection]
    P_A --> E[Diversity Sampler]
    P_B --> E
    P_C --> E
    E --> F[Output:<br/>JSONL Trajectories +<br/>Tool Registry]
    F -.feeds.-> G[4-Stage Training<br/>SFT → DPO → ODPO → GRPO]
```

The five layers, in order:

1. **Schema Inference** — auto-detect entities, actions, and state transitions from the seed dataset.
2. **Tool Synthesis** — generate domain-specific tools + register general-purpose tools.
3. **Trajectory Generator** — run the three paths in parallel.
4. **Diversity Sampler** — bucket by (task_type × difficulty × language × tool_combination) and cap each bucket to prevent hot-trajectory over-representation.
5. **Output** — JSONL trajectories + tool registry + a manifest of what got dropped and why.

Each layer is a separate module; you can swap implementations (e.g., use a different teacher model for Path A without touching Paths B/C).

---

## The tool layer

The tool layer is split into two parts: **general tools** that ship with the pipeline, and **custom tools** synthesized from the seed dataset's schema.

### General tools (always available)

These cover the most common agentic actions and are environment-backed (real execution against a sandbox):

| Tool | Purpose | Notes |
|---|---|---|
| `file_read(path)` | Read file from sandbox | Mounts seed-dataset assets read-only |
| `file_write(path, content)` | Write file in sandbox | Quota-limited; resets per trajectory |
| `bash(command, timeout=30)` | Execute shell command | Sandboxed; safe subset of binaries |
| `web_search(query)` | Search the web | Real search engine, results cached for reproducibility |
| `web_fetch(url)` | Fetch URL content | Allowlist + cache |
| `python_exec(code)` | Run Python in a Jupyter-like REPL | State persists within a trajectory |
| `abstain(reason)` | Refuse to answer | Meta-tool; treated specially in reward function |

### Custom tools (synthesized from seed data)

The Tool Synthesis layer inspects the seed dataset's schema and generates tools that mirror the domain's action space. Each synthesized tool has:

- **Name** — `snake_case`, prefixed by domain (e.g. `dnd_roll_dice`)
- **JSON schema** — typed arguments and return type
- **Description** — natural-language doc auto-extracted from seed data examples
- **Implementation** — either a real backend (rule engine, KB lookup) or a frozen-snapshot replay against the seed's observed states
- **Provenance** — pointer back to the seed examples used to derive the tool

For FIREBALL, synthesized tools include `roll_dice`, `lookup_spell`, `lookup_creature`, `check_character_state`, `apply_damage`, `cast_spell`, `move_character`, `query_rules`. Full list and examples in [`docs/fireball-example.md`](./docs/fireball-example.md).

### How synthesis works

```mermaid
flowchart LR
    A[Seed Dataset] --> B[Entity Extractor<br/>LLM + schema]
    A --> C[Action Extractor<br/>verb-pattern + LLM]
    A --> D[State-Diff Miner]
    B --> E[Tool Spec Generator]
    C --> E
    D --> E
    E --> F[Tool Registry<br/>tools.json + impls]
```

Four sub-steps:

1. **Entity extraction** — what types of things exist? (character, spell, creature, item)
2. **Action extraction** — what verbs / state-changes appear? (attack, cast, move, heal)
3. **State-diff mining** — for each action, look at the before/after game-state delta to infer return types and side effects.
4. **Spec generation** — produce a JSON schema for each tool, plus a description templated from real seed examples.

Implementations are auto-generated for read-only tools (lookups) by indexing the seed data; for state-mutating tools (e.g. `apply_damage`), the pipeline records the observed (input → state-delta) pairs and replays them at trajectory-rollout time, so the tool returns the canonical outcome rather than a model-imagined one.

### Why synthesize tools instead of hand-coding them?

Three reasons:

1. **Coverage matches the seed.** Tools defined from data won't have gaps the model can exploit ("I needed a tool for X but there isn't one, so I'll hallucinate the answer").
2. **Provenance enables faithfulness checks.** Every tool call can be checked against the seed-data example it was derived from — this is what feeds the NLI-based hallucination filter in Path B.
3. **Generalizes.** The same code that generates D&D tools generates bid-extraction tools, code-agent tools, etc.

---

## The three trajectory paths

Paths run in parallel. Each contributes a different shape of training signal.

### Path A: Teacher-replay + usefulness filtering

**Goal:** high-volume in-distribution trajectories with per-step labels.

**Method:** for each seed-data input, run a strong teacher (Sonnet / GPT-class / your existing production agent) with the synthesized tools, log the full ReAct trajectory, then apply a four-step filter:

1. **Completeness** — trajectory must terminate with `final_answer` (or `abstain`), no mid-flight crash.
2. **Outcome correctness** — final answer matches seed-data ground truth (and, where applicable, passes a downstream validation check).
3. **Per-step usefulness gain** — for each tool-call step, measure how much it raises the log-probability of the correct `final_answer` under a small reference model. Steps with gain ≤ 0 are redundant; trajectories with >30% redundant steps are dropped entirely.
4. **Diversity sampling** — bucket by (task_type × difficulty × language × tool_combination) and cap each bucket.

Usefulness gain formula:

```python
def usefulness_gain(trajectory, step_idx, ref_model):
    """gain > 0 → step was useful;  gain ≤ 0 → step was redundant"""
    full      = trajectory
    truncated = drop_step_and_observation(trajectory, step_idx)
    logp_full = ref_model.score(full.until_final,      full.final_answer)
    logp_drop = ref_model.score(truncated.until_final, full.final_answer)
    return logp_full - logp_drop
```

The reference model is a small bootstrap checkpoint (e.g., Qwen-8B-Base SFT'd on 5k unfiltered samples). Crucially, **it is NOT the final Stage-1 model** — using the model to filter its own training data introduces a circular dependency and inflates eval metrics.

### Path B: DFSDT multi-path search

**Goal:** for the same input, produce multiple distinct correct strategies (typically 3–5), so the model learns flexibility instead of memorizing one call order.

**Method:** on the top ~10% hardest inputs (selected by Path A teacher disagreement or low downstream confidence), run **DFSDT** (Depth-First Search with Dynamic Termination) using a larger, more capable teacher. At each branch point, the search explores alternative tool choices and prunes branches that violate the two acceptance conditions:

1. `final_answer` matches ground truth.
2. Every `thought` step is **non-hallucinated** — facts mentioned in the thought must be entailed (NLI score ≥ 0.5) by some tool observation in the trajectory.

The second condition is what makes the data useful. We initially only enforced (1), and "final answer right but middle thoughts running wild" trajectories slipped through. Models trained on those learn that BS-ing is fine as long as you end up correct. The NLI check kills this — your tool registry's provenance metadata is what makes the check tractable.

### Path C: Preference pairs + rejection samples

**Goal:** teach the model the boundary between good and bad — successes alone don't define this.

Two sub-paths:

**C.1 Preference pairs (for DPO/ODPO):**

```text
For each input:
  - Have an early SFT checkpoint sample 8 trajectories (temperature=0.8)
  - Sort by outcome reward
  - winner = best;  loser = worst (must have outcome=wrong)
  - Emit (winner, loser) pair
```

**C.2 Rejection samples (independent failure set):**

Failure trajectories are kept un-paired and labeled by **failure mode**. Empirically the top modes (your distribution will differ slightly):

| Failure mode | Typical share | Diagnostic |
|---|---|---|
| Premature `final_answer` (skipped tools) | 30%+ | Tool calls = 0 |
| Tool-call loop (same tool 3+ times) | 20%+ | Repeated identical call |
| `abstain` as a lazy option | ~20% | Abstained when ground truth answerable |
| Tool argument hallucination | ~15% | Arg value not in observation history |
| Thought–action mismatch | ~10% | Thought says X, action does Y |
| Other | residual | — |

These feed the reward-model training (Part 3 of the training curriculum) and the abstention layer (Part 4).

---

## Output format

One trajectory per JSONL line. Stable schema across all three paths so a downstream training pipeline doesn't need path-specific parsers.

```json
{
  "trajectory_id": "fireball_t_000123",
  "path": "A",
  "task_type": "combat_turn",
  "difficulty": 0.62,
  "language": "en",
  "system_prompt": "You are a D&D 5e agent...",
  "user_input": { ... },
  "trajectory": [
    {
      "step": 1,
      "role": "assistant",
      "thought": "...",
      "action": { "tool": "check_character_state", "args": {"id": "pc_3"} },
      "label": { "action_correct": true, "thought_quality": 0.9 }
    },
    {
      "step": 2,
      "role": "tool",
      "name": "check_character_state",
      "content": { "hp": 22, "ac": 16, ... }
    },
    ...
  ],
  "meta": {
    "construction_path": "production_filtered",
    "usefulness_gain_per_step": [2.1, 0.8, 1.4, 0.05, 1.7],
    "alternative_paths_count": 3,
    "outcome_correct": true
  }
}
```

Preference pairs use the same schema but emit a 2-element array:

```json
{ "pair_id": "...", "winner": { ...trajectory... }, "loser": { ...trajectory... } }
```

Rejection samples carry an extra `failure_mode` key. See [`docs/schema.md`](./docs/schema.md) for the full spec.

---

## Worked example: FIREBALL (D&D)

[FIREBALL](https://arxiv.org/abs/2305.01528) is a dataset of Dungeons & Dragons actual-play sessions with **structured game state snapshots** alongside the natural-language transcripts — meaning we have both the "what was said" and the "what the game state actually was" at every turn. This is unusually clean ground truth and makes FIREBALL an ideal seed dataset.

A full walkthrough — schema, synthesized tools, sample trajectory, filtering decisions — is in [`docs/fireball-example.md`](./docs/fireball-example.md). The short version:

- **Schema inference** identifies entities (`Character`, `Creature`, `Spell`, `Item`, `Location`) and actions (`attack`, `cast_spell`, `move`, `apply_damage`, `heal`, ...).
- **Tool synthesis** produces ~12 domain tools (`roll_dice`, `lookup_spell`, `apply_damage`, ...), backed by the FIREBALL state snapshots for replay-faithful execution.
- **Path A** uses GPT-class or Claude as teacher to generate ReAct trajectories for each player turn; usefulness filtering trims spurious dice rolls and stat checks.
- **Path B** explores alternative strategies (e.g., "cast Shield" vs. "use Action Surge" for the same combat turn) — both valid, distinct enough to broaden the policy.
- **Path C** captures common failure modes: hallucinated spells, illegal moves, ignored game-state constraints.

Expected output for a single 4-hour session: ~150 Path A trajectories, ~30 Path B multi-path inputs, ~50 Path C pairs.

---

## Repo structure

```
agentic-trajectory-synth/
├── README.md                          ← this file
├── docs/
│   ├── fireball-example.md            ← FIREBALL worked example
│   ├── schema.md                      ← output JSONL schema
│   ├── tool-synthesis.md              ← deep dive on tool synthesis
│   └── reward-and-failure-modes.md    ← how failure modes feed RM training
├── src/
│   ├── schema_inference/              ← entity/action/state extraction
│   ├── tool_synthesis/                ← tool spec + impl generation
│   ├── paths/
│   │   ├── path_a_teacher_replay.py
│   │   ├── path_b_dfsdt.py
│   │   └── path_c_preference.py
│   ├── filters/
│   │   ├── usefulness_gain.py
│   │   ├── nli_faithfulness.py
│   │   └── diversity_sampler.py
│   └── io/                            ← JSONL writer, manifest, provenance
├── examples/
│   ├── fireball/                      ← FIREBALL adapter + sample run
│   └── bid_extraction/                ← reference adapter for the bid-response domain
├── tools_registry/                    ← synthesized tool defs land here
├── training/                          ← link or submodule to the 4-stage curriculum repo
└── tests/
```

The four training-stage docs (Part 1–4) live in `training/` — pulled in as a submodule or sibling repo so this one stays focused on data engineering.

---

## Roadmap & open questions

**Roadmap:**

- [ ] v0.1: FIREBALL end-to-end (Path A only)
- [ ] v0.2: Path B (DFSDT) + NLI faithfulness filter
- [ ] v0.3: Path C (preference + rejection)
- [ ] v0.4: Bid-extraction adapter as second worked example
- [ ] v0.5: Tool-synthesis fully automated (currently semi-manual for new domains)
- [ ] v1.0: Public release + paper

**Open questions for the team:**

1. **Reference model for usefulness gain.** Bootstrap SFT'd Qwen-8B-Base is the obvious choice but it's domain-naive. Worth trying a small domain-tuned model trained on Path A's first 5k? Trade-off: better filtering vs. higher circular-dependency risk.
2. **NLI threshold for Path B.** 0.5 is a guess inherited from the bid project. May want per-domain calibration.
3. **How to handle seed datasets without explicit ground truth** (e.g., raw forum data). Worth a separate "weak supervision" branch?
4. **Tool execution sandbox.** Per-trajectory ephemeral containers (slow but isolated) vs. shared sandbox with state reset (fast, risk of bleed)?

Open an issue or DM Beibei for any of the above.

---

## Related work

This pipeline draws on:

- **Toolformer** (Schick et al., 2023) — usefulness-gain formulation for tool-call filtering
- **DFSDT** (from ToolLLM / Qin et al., 2023) — depth-first search with dynamic termination for multi-path tool use
- **Agent Q** (Putta et al., 2024) — preference-pair construction for agent RL
- **CLAIR** (Doddapaneni et al., 2024) — minimal-edit adversarial negatives (referenced in the reward-model layer)
- **R-Tuning** (Zhang et al., NAACL 2024) — knowledge-boundary labeling (used in the abstention training, Part 4)
- **Self-Consistency** (Wang et al., ICLR 2023) — sampling consistency as a confidence signal (Part 4)
- **ReCoVERR** (Dhuliawala et al.) — abstention-retry pattern (Part 4)

---

## License

TBD (likely Apache 2.0). Don't commit any client data to this repo — see `.gitignore` and the data-handling guide in `docs/`.
