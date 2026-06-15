# Output Schema

Every trajectory the pipeline emits follows the schema below. Stable across all three paths so downstream training code doesn't branch on path.

## Path A and Path B trajectories

```jsonc
{
  // Identity
  "trajectory_id": "string",         // unique, format: <seed>_t_<6-digit>
  "path": "A" | "B",                 // which path produced this
  "seed_input_id": "string",         // pointer to source row in seed dataset

  // Task metadata
  "task_type": "string",             // e.g. "combat_turn", "field_extraction"
  "difficulty": 0.0,                 // float in [0, 1], from a calibrated difficulty estimator
  "language": "string",              // BCP-47 (en, zh, es, ...)

  // Prompts
  "system_prompt": "string",
  "user_input": {},                  // free-form, domain-specific

  // The actual trajectory
  "trajectory": [
    {
      "step": 1,
      "role": "assistant" | "tool" | "user",
      // assistant steps:
      "thought": "string",
      "action": { "tool": "string", "args": {} },
      "label": {                     // per-step label (Path A has these; Path B partial)
        "action_correct": true,
        "thought_quality": 0.9       // float in [0, 1]
      }
      // tool steps:
      // "name": "string",
      // "content": {}                // tool return value
    }
    // ... more steps ...
  ],

  // Provenance + filter outputs
  "meta": {
    "construction_path": "production_filtered" | "dfsdt_multipath",
    "usefulness_gain_per_step": [1.8, null, 2.1, ...],   // null for tool steps
    "alternative_paths_count": 4,    // how many distinct correct paths exist for this input
    "outcome_correct": true,
    "outcome_match_to_seed": "exact" | "near" | "diverged",
    "teacher_model": "string",       // which model generated the rollout
    "filter_decisions": {            // why this survived
      "completeness": "pass",
      "outcome": "pass",
      "usefulness": { "pass": true, "low_gain_share": 0.20 }
    }
  }
}
```

## Path C preference pairs

```jsonc
{
  "pair_id": "string",
  "seed_input_id": "string",
  "task_type": "string",
  "difficulty": 0.55,
  "score_diff": 0.43,                // RM score difference, used for hard-pair filtering
  "winner": { /* full trajectory object as above */ },
  "loser":  { /* full trajectory object as above */ }
}
```

## Path C rejection samples

```jsonc
{
  "rejection_id": "string",
  "seed_input_id": "string",
  "failure_mode": "premature_final_answer"
                 | "tool_call_loop"
                 | "abstain_as_lazy"
                 | "arg_hallucination"
                 | "thought_action_mismatch"
                 | "other",
  "failure_step": 3,                  // the step where the failure occurred
  "trajectory": { /* full trajectory object */ },
  "meta": {
    "auto_labeled": true,             // false if a human labeled
    "annotator": "string"
  }
}
```

## Conventions

- **Snake_case** everywhere in JSON keys.
- **Stable IDs.** Seed IDs and trajectory IDs are stable across re-runs; tool calls within a trajectory are referenced by step number.
- **Null-safe.** `usefulness_gain_per_step` has `null` entries for tool-role steps (the metric is only defined on assistant-role steps).
- **No PII or client data** ever lands in this schema. Seed adapters scrub before emitting.
