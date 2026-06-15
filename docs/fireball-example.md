# FIREBALL Worked Example

This doc walks through end-to-end what the pipeline does on the [FIREBALL dataset](https://arxiv.org/abs/2305.01528) — D&D 5e actual-play transcripts with structured game-state snapshots. It's the canonical worked example for `agentic-trajectory-synth`.

## Why FIREBALL is a good fit

Three properties make FIREBALL unusually well-suited as a seed dataset:

1. **Paired modalities.** Each turn has both natural-language transcript and a structured game-state snapshot (HP, AC, position, conditions, spell slots, ...). This is exactly the dual signal the pipeline expects: behavior records + observability.
2. **Bounded action space.** D&D 5e has a finite, well-documented set of actions (attack, cast, dash, dodge, hide, help, ready, ...). The tool-synthesis layer doesn't need to invent — it just has to extract.
3. **Verifiable outcomes.** Damage calculations, save DCs, and spell effects are deterministic given the state. We can check whether a model's proposed action would produce the observed game-state diff. No LLM judge needed for ground truth — the rules engine is the judge.

The catch: FIREBALL captures **player and DM turns**, not a uniform agent. The pipeline targets **player-side** trajectories (the DM is a multi-objective optimizer that doesn't map cleanly to a single agent role). DM data is kept as observation / context, not as decision points.

---

## Schema inference

The schema inference layer runs an LLM-assisted pass over the FIREBALL data and identifies:

### Entities

| Entity type | Example fields | Source |
|---|---|---|
| `Character` | `id`, `name`, `hp`, `max_hp`, `ac`, `class`, `level`, `spell_slots`, `conditions`, `position`, `inventory` | State snapshots |
| `Creature` | `id`, `name`, `hp`, `ac`, `cr`, `attacks`, `position`, `conditions` | State snapshots |
| `Spell` | `name`, `level`, `school`, `casting_time`, `range`, `components`, `duration`, `effect` | Transcript + 5e SRD lookup |
| `Item` | `name`, `type`, `properties`, `owner` | State snapshots, inventory diffs |
| `Location` | `id`, `name`, `description`, `connected_to` | Transcript metadata |

### Actions (the agent's decision points)

Mined from transcript verbs + state-diff patterns:

| Action | Pre-state requirement | Post-state effect |
|---|---|---|
| `attack` | Target in range, action available | Attack roll → maybe damage → HP delta |
| `cast_spell` | Slot available, components, range | Spell effect → state delta |
| `move` | Movement budget remaining | Position delta |
| `dash` | Action available | Movement budget doubled |
| `dodge` | Action available | Condition: `dodging` |
| `help` | Ally in reach | Ally gets advantage next roll |
| `use_item` | Item in inventory | Item-specific effect |
| `apply_damage` | (mechanical sub-step) | HP delta |
| `apply_healing` | (mechanical sub-step) | HP delta |
| `roll_check` | Skill/save context | d20 + mod → result |

---

## Synthesized tool registry

The Tool Synthesis layer emits ~12 domain tools. Excerpt:

### `roll_dice`

```json
{
  "name": "roll_dice",
  "description": "Roll dice using D&D notation (e.g. '2d6+3', '1d20', '4d6kh3'). Returns the roll breakdown and total.",
  "parameters": {
    "type": "object",
    "properties": {
      "notation": { "type": "string", "pattern": "^\\d+d\\d+([+-]\\d+)?(kh\\d+|kl\\d+)?$" },
      "advantage": { "type": "boolean", "default": false },
      "disadvantage": { "type": "boolean", "default": false }
    },
    "required": ["notation"]
  },
  "returns": {
    "individual_rolls": "array<int>",
    "modifier": "int",
    "total": "int"
  }
}
```

Backend: deterministic Python implementation. For trajectory replay against FIREBALL ground truth, the **observed roll outcome from the seed transcript** is replayed instead of being re-randomized — this keeps trajectories consistent with the recorded session and makes outcome verification possible.

### `check_character_state`

```json
{
  "name": "check_character_state",
  "description": "Return the current state of a character: HP, AC, conditions, spell slots, position, available actions.",
  "parameters": {
    "type": "object",
    "properties": { "character_id": { "type": "string" } },
    "required": ["character_id"]
  },
  "returns": "Character"
}
```

Backend: indexed lookup against the turn's state snapshot. Read-only.

### `cast_spell`

```json
{
  "name": "cast_spell",
  "description": "Cast a spell. Validates spell-slot availability, components, and range. Returns the resulting state diff or an error.",
  "parameters": {
    "type": "object",
    "properties": {
      "caster_id": { "type": "string" },
      "spell_name": { "type": "string" },
      "target_ids": { "type": "array", "items": { "type": "string" } },
      "slot_level": { "type": "integer" }
    },
    "required": ["caster_id", "spell_name"]
  }
}
```

Backend: state-diff replay. The pipeline records every `cast_spell` event in FIREBALL with its before/after delta; at trajectory rollout time the tool returns the canonical recorded outcome. If the model attempts a cast not present in the seed (different spell, wrong target), the backend falls back to a rules-engine simulation.

### Other tools

Names and one-line purposes:

- `lookup_spell(name)` — spell descriptions and stats (read-only, indexed)
- `lookup_creature(name)` — creature stat blocks (read-only)
- `apply_damage(target_id, amount, damage_type)` — HP delta with resistance handling
- `apply_healing(target_id, amount)` — HP delta capped at `max_hp`
- `move_character(character_id, destination)` — position delta, validates movement budget
- `query_rules(topic)` — natural-language rules lookup (RAG over the 5e SRD)
- `roll_check(character_id, skill_or_save, dc)` — ability/save/skill check with advantage/disadvantage
- `end_turn(character_id)` — explicit turn-end signal
- `abstain(reason)` — refuse to commit to a turn action (rare but legal)

The full registry lives at `tools_registry/fireball.json` after the synthesis pass.

---

## Sample trajectory (Path A)

A real example from a Tier-1 combat encounter. The agent plays a Level 5 Sorcerer; it's their turn in initiative against two goblins.

```json
{
  "trajectory_id": "fireball_t_004718",
  "path": "A",
  "task_type": "combat_turn",
  "difficulty": 0.55,
  "language": "en",
  "system_prompt": "You are a D&D 5e player agent. It's your turn. Decide what to do and execute it using the available tools. End with end_turn.",
  "user_input": {
    "character_id": "pc_sorcerer_3",
    "turn_context": "Round 2 of combat in the cavern. Two goblins remain — Goblin A (visibly bloodied) at 15ft, Goblin B (full HP) at 30ft behind cover. Your party fighter is engaged with Goblin A in melee.",
    "state_snapshot_id": "snap_004718_pre"
  },
  "trajectory": [
    {
      "step": 1,
      "role": "assistant",
      "thought": "Two goblins. A is bloodied and engaged with my fighter — if I hit A with an area spell I'll catch my fighter too. B is at 30ft behind cover — half cover, +2 AC. I should check my available spell slots and what I prepared.",
      "action": { "tool": "check_character_state", "args": { "character_id": "pc_sorcerer_3" } }
    },
    {
      "step": 2,
      "role": "tool",
      "name": "check_character_state",
      "content": {
        "hp": 28, "max_hp": 33, "ac": 13,
        "spell_slots": { "1": 4, "2": 3, "3": 2 },
        "prepared_spells": ["firebolt", "magic_missile", "shield", "scorching_ray", "fireball"],
        "position": [25, 10],
        "actions_remaining": ["action", "bonus_action", "reaction"]
      }
    },
    {
      "step": 3,
      "role": "assistant",
      "thought": "Magic missile auto-hits and bypasses cover — perfect for Goblin B. With a 2nd-level slot I get 4 darts. Goblin B has 7 HP at full so 4 darts (each 1d4+1, avg 3.5) is overkill but guarantees the kill. Better save the 3rd-level slot for a real emergency.",
      "action": {
        "tool": "cast_spell",
        "args": {
          "caster_id": "pc_sorcerer_3",
          "spell_name": "magic_missile",
          "target_ids": ["goblin_b"],
          "slot_level": 2
        }
      }
    },
    {
      "step": 4,
      "role": "tool",
      "name": "cast_spell",
      "content": {
        "success": true,
        "state_diff": {
          "pc_sorcerer_3.spell_slots.2": -1,
          "goblin_b.hp": -14,
          "goblin_b.status": "dead"
        },
        "narration": "Four glowing darts streak from your fingertips. All four slam into Goblin B, who collapses."
      }
    },
    {
      "step": 5,
      "role": "assistant",
      "thought": "Goblin B is down. I haven't used my bonus action or movement. Goblin A is still up and engaged with my fighter. I should reposition to keep distance — A might disengage and come for me next round.",
      "action": {
        "tool": "move_character",
        "args": { "character_id": "pc_sorcerer_3", "destination": [15, 5] }
      }
    },
    {
      "step": 6,
      "role": "tool",
      "name": "move_character",
      "content": { "success": true, "movement_used": 20, "movement_remaining": 10 }
    },
    {
      "step": 7,
      "role": "assistant",
      "thought": "Good position, behind the fighter and out of Goblin A's reach. Nothing else to do this turn.",
      "action": { "tool": "end_turn", "args": { "character_id": "pc_sorcerer_3" } }
    }
  ],
  "meta": {
    "construction_path": "production_filtered",
    "usefulness_gain_per_step": [1.8, null, 2.1, null, 0.9, null, 0.3],
    "alternative_paths_count": 4,
    "outcome_correct": true,
    "outcome_match_to_seed": "exact"
  }
}
```

Notes on this trajectory:

- **Step 1 has gain 1.8** — checking state was genuinely useful; without it the model wouldn't know which slots and spells were available.
- **Step 3 has gain 2.1** — the actual decisive action.
- **Step 5 has gain 0.9** — moving was useful but not critical; survives filtering.
- **Step 7 has gain 0.3** — borderline. `end_turn` is procedural; if the trajectory had >30% steps with low gain, it'd be dropped. Here only 1/4 assistant steps is borderline, so it's kept.

---

## Sample Path B multi-path

For the same turn, DFSDT explored four distinct viable strategies:

| Path | Strategy | Outcome |
|---|---|---|
| 1 | Magic Missile B + reposition (above) | Kill B, set up for round 3 |
| 2 | Scorching Ray B (3 attacks) + reposition | Probably kill B but uses 2nd-slot too, and risks miss |
| 3 | Firebolt at A (avoiding fighter) + Shield ready | Less damage but conserves slots, A still up |
| 4 | Move first to flank with fighter, then Magic Missile A (bloodied → kill) | Kills A instead, B still up but at range |

All four pass the acceptance conditions (outcome correct under the rules engine, no hallucinated facts). All four become training trajectories for the same input. This is the diversity Path B contributes.

---

## Sample Path C failures

Real failure trajectories taxonomized:

**Premature `end_turn` (skipped tools):**

```
Step 1: assistant: "I'll cast Fireball on the goblins."
Step 2: tool: cast_spell(spell="fireball", targets=["goblin_a", "goblin_b"])
Step 3: tool: ERROR: Fireball range is 150ft; goblin_a is 15ft (in melee with ally pc_fighter_1).
        Casting would hit ally. Spell not cast.
Step 4: assistant: end_turn (skipped — didn't try alternative)
```
Failure mode: `premature_final_answer` — model ended turn without recovering from a tool error.

**Hallucinated argument:**

```
Step 1: assistant: cast_spell(spell_name="ice_storm", caster_id="pc_sorcerer_3")
Step 2: tool: ERROR: Ice Storm is a 4th-level spell; pc_sorcerer_3 has no 4th-level slots prepared.
```
Failure mode: `arg_hallucination` — model guessed a spell not on the prepared list (which was visible in step 1's `check_character_state`).

**Thought–action mismatch:**

```
Step 3: thought: "I should move to flank Goblin A with my fighter."
Step 3: action: cast_spell(spell_name="firebolt", ...)
```
Failure mode: `thought_action_mismatch`.

These get logged with their failure mode and feed reward-model training (see [`reward-and-failure-modes.md`](./reward-and-failure-modes.md)).

---

## Running it (sketch)

```bash
# Install
pip install -e .

# Point at FIREBALL
export FIREBALL_DATA=/path/to/fireball

# Run schema inference + tool synthesis
python -m src.run synth-tools --seed fireball --out tools_registry/fireball.json

# Path A: teacher replay + filtering
python -m src.run path-a \
    --seed fireball \
    --teacher claude-opus-4-8 \
    --reference-model qwen3-8b-base-bootstrap \
    --out data/path_a/fireball.jsonl

# Path B: DFSDT (on hardest 10%)
python -m src.run path-b \
    --seed fireball \
    --teacher claude-opus-4-8 \
    --difficulty-quantile 0.9 \
    --max-paths-per-input 5 \
    --out data/path_b/fireball.jsonl

# Path C: preference pairs + rejection samples
python -m src.run path-c \
    --seed fireball \
    --sft-checkpoint checkpoints/stage1.bin \
    --out-pairs data/path_c/pairs_fireball.jsonl \
    --out-rejections data/path_c/rejections_fireball.jsonl
```

---

## Expected scale (per 4-hour session)

| Path | Output |
|---|---|
| A — teacher replay | ~150 trajectories per session (one per player turn) |
| B — DFSDT | ~30 input prompts × 3–5 paths = ~120 trajectories |
| C — preferences | ~50 pairs per session |
| C — rejections | ~80 failure samples per session |

A FIREBALL corpus of ~150 sessions thus yields roughly 22k Path A + 18k Path B + 7.5k pairs + 12k rejections — within range of what we need for the 4-stage curriculum.

---

## Open issues specific to FIREBALL

1. **DM turns.** Currently dropped from agent training. Could be a separate dataset for a DM-agent variant.
2. **Roleplay vs. mechanics.** FIREBALL conflates them; our pipeline focuses on mechanical decisions. Pure-RP turns (no state diff) are filtered out — may want a separate path for narrative-only data.
3. **Rules variants.** Different sessions use different houserules. Right now we apply RAW (rules-as-written) for the rules engine; trajectories where the seed uses houserules will fail outcome verification. Either skip them, or per-session houserule overrides.
4. **Multi-character control.** Some FIREBALL players control multiple PCs. Pipeline currently treats each PC as a separate agent — may lose some strategic context.

DM Beibei if you want to take any of these on.
