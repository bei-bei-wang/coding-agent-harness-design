#!/usr/bin/env python3
"""
Convert FIREBALL D&D dataset (HuggingFace) → trajectory JSONL format
for agentic post-training.

Usage:
    python convert.py                          # download + convert all
    python convert.py --local-dir /path/to/fireball  # convert already-downloaded
    python convert.py --max-sessions 10        # test with small subset
    python convert.py --skip-download          # reuse cached download
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional, Tuple, List, Dict

import jsonlines
from huggingface_hub import snapshot_download, hf_hub_download


REPO_ID = "lara-martin/FIREBALL"
SYSTEM_PROMPT = (
    "You are a D&D 5e player agent. It's your turn in combat. "
    "Assess the situation by checking character states, then decide and "
    "execute your action using the available tools. End with end_turn."
)


# ---------------------------------------------------------------------------
# Command parsing: Avrae commands → tool calls
# ---------------------------------------------------------------------------

def _tokenize_command(cmd: str) -> list[str]:
    """Split command respecting double-quoted strings."""
    tokens = []
    current = []
    in_quotes = False
    for ch in cmd:
        if ch == '"':
            in_quotes = not in_quotes
        elif ch == ' ' and not in_quotes:
            if current:
                tokens.append("".join(current))
                current = []
        else:
            current.append(ch)
    if current:
        tokens.append("".join(current))
    return tokens


def parse_avrae_command(cmd: str) -> dict:
    """Parse an Avrae bot command into a tool name + args dict."""
    cmd = cmd.strip()
    tokens = _tokenize_command(cmd)
    if not tokens:
        return {"tool": "end_turn", "args": {}}

    prefix = tokens[0].lower()

    if prefix in ("!cast",):
        return _parse_cast(tokens[1:])
    elif prefix in ("!a", "!attack"):
        return _parse_attack(tokens[1:])
    elif prefix == "!i" and len(tokens) > 1 and tokens[1].lower() in ("a", "attack"):
        return _parse_initiative_action(tokens[2:])
    else:
        return {"tool": "initiative_action", "args": {"raw_command": cmd}}


AVRAE_BARE_FLAGS = {"adv", "dis", "sadv", "sdis", "crit", "nocrit", "hit", "miss",
                     "max", "magical", "silvered", "nocrits"}

def _parse_cast(tokens: list[str]) -> dict:
    args: dict[str, Any] = {}
    spell_parts = []
    targets = []
    seen_target = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "-t" and i + 1 < len(tokens):
            targets.append(tokens[i + 1])
            seen_target = True
            i += 2
        elif tok.startswith("-"):
            key = tok.lstrip("-")
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("-") and tokens[i + 1].lower() not in AVRAE_BARE_FLAGS:
                args[key] = tokens[i + 1]
                i += 2
            else:
                args[key] = True
                i += 1
        elif tok.lower() in AVRAE_BARE_FLAGS:
            args[tok.lower()] = True
            i += 1
        elif not seen_target:
            spell_parts.append(tok)
            i += 1
        else:
            args.setdefault("extra", []).append(tok)
            i += 1

    args["spell_name"] = " ".join(spell_parts) if spell_parts else "unknown"
    if targets:
        args["target_ids"] = targets
    return {"tool": "cast_spell", "args": args}


def _parse_attack(tokens: list[str]) -> dict:
    args: dict[str, Any] = {}
    weapon_parts = []
    targets = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "-t" and i + 1 < len(tokens):
            targets.append(tokens[i + 1])
            i += 2
        elif tok == "-rr" and i + 1 < len(tokens):
            args["repeat"] = int(tokens[i + 1])
            i += 2
        elif tok.startswith("-"):
            key = tok.lstrip("-")
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                args[key] = tokens[i + 1]
                i += 2
            else:
                args[key] = True
                i += 1
        else:
            weapon_parts.append(tok)
            i += 1

    args["weapon"] = " ".join(weapon_parts) if weapon_parts else "unknown"
    if targets:
        args["target_ids"] = targets
    return {"tool": "attack", "args": args}


def _parse_initiative_action(tokens: list[str]) -> dict:
    args: dict[str, Any] = {}
    action_parts = []
    targets = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "-t" and i + 1 < len(tokens):
            targets.append(tokens[i + 1])
            i += 2
        elif tok == "-rr" and i + 1 < len(tokens):
            args["repeat"] = int(tokens[i + 1])
            i += 2
        elif tok.startswith("-"):
            key = tok.lstrip("-")
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                args[key] = tokens[i + 1]
                i += 2
            else:
                args[key] = True
                i += 1
        else:
            action_parts.append(tok)
            i += 1

    args["action_name"] = " ".join(action_parts) if action_parts else "unknown"
    if targets:
        args["target_ids"] = targets
    return {"tool": "initiative_action", "args": args}


# ---------------------------------------------------------------------------
# Task-type classification
# ---------------------------------------------------------------------------

def classify_task_type(commands: list[str], has_current_actor: bool) -> str:
    if not commands:
        return "combat_turn"

    prefixes = set()
    for c in commands:
        tokens = c.strip().split()
        if tokens:
            prefixes.add(tokens[0].lower())

    if "!cast" in prefixes:
        return "spell_cast"
    if "!a" in prefixes or "!attack" in prefixes:
        return "attack"
    if "!i" in prefixes:
        return "combat_turn"
    if not has_current_actor:
        return "non_combat"
    return "combat_turn"


# ---------------------------------------------------------------------------
# Difficulty estimation
# ---------------------------------------------------------------------------

def _parse_hp(hp_str: str) -> tuple[int, int] | None:
    """Parse '<28/33 HP; ...>' → (28, 33)."""
    if not hp_str:
        return None
    m = re.search(r"<(\d+)/(\d+)\s*HP", hp_str)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def estimate_difficulty(turn: dict) -> float:
    combat_state = turn.get("combat_state_before", [])
    if not combat_state:
        return 0.3

    num_combatants = len(combat_state)
    num_factor = min(num_combatants / 12.0, 1.0)

    hp_ratios = []
    for actor in combat_state:
        parsed = _parse_hp(actor.get("hp", ""))
        if parsed and parsed[1] > 0:
            hp_ratios.append(parsed[0] / parsed[1])

    avg_hp_ratio = sum(hp_ratios) / len(hp_ratios) if hp_ratios else 1.0
    damage_pressure = 1.0 - avg_hp_ratio

    current_actor = turn.get("current_actor")
    actor_complexity = 0.0
    if current_actor:
        spells = current_actor.get("spells", "") or ""
        actions = current_actor.get("actions", "") or ""
        num_options = len(spells.split(",")) + len(actions.split(",")) if spells or actions else 1
        actor_complexity = min(num_options / 30.0, 1.0)

    commands = turn.get("commands_norm", [])
    cmd_complexity = 0.0
    for cmd in commands:
        if "-f " in cmd or "-d1" in cmd:
            cmd_complexity += 0.2
        if "sdis" in cmd or "adv" in cmd:
            cmd_complexity += 0.1
    cmd_complexity = min(cmd_complexity, 1.0)

    difficulty = (
        0.25 * num_factor
        + 0.25 * damage_pressure
        + 0.30 * actor_complexity
        + 0.20 * cmd_complexity
    )
    return round(max(0.05, min(difficulty, 0.99)), 2)


# ---------------------------------------------------------------------------
# State snapshot → tool-response content
# ---------------------------------------------------------------------------

def actor_to_state_dict(actor: dict) -> dict:
    hp_parsed = _parse_hp(actor.get("hp", ""))
    result = {"name": actor.get("name", "unknown")}
    if hp_parsed:
        result["hp"] = hp_parsed[0]
        result["max_hp"] = hp_parsed[1]
    if actor.get("class"):
        result["class"] = actor["class"]
    if actor.get("race"):
        result["race"] = actor["race"]
    if actor.get("effects"):
        result["effects"] = actor["effects"]
    if actor.get("attacks"):
        result["attacks"] = actor["attacks"]
    if actor.get("spells"):
        result["spells"] = actor["spells"]
    if actor.get("actions"):
        result["actions"] = actor["actions"]
    return result


def build_combat_summary(combat_state: list[dict]) -> list[dict]:
    return [actor_to_state_dict(a) for a in combat_state]


def compute_state_diff(before: list[dict], after: list[dict]) -> dict:
    """Compute a diff between combat_state_before and combat_state_after."""
    before_map = {a.get("name", ""): a for a in before}
    after_map = {a.get("name", ""): a for a in after}

    diff = {}
    all_names = set(before_map.keys()) | set(after_map.keys())
    for name in all_names:
        b = before_map.get(name)
        a = after_map.get(name)
        if b and not a:
            diff[name] = {"status": "removed"}
        elif a and not b:
            diff[name] = {"status": "added", **actor_to_state_dict(a)}
        elif b and a:
            bd = actor_to_state_dict(b)
            ad = actor_to_state_dict(a)
            changes = {k: ad[k] for k in ad if ad.get(k) != bd.get(k)}
            if changes:
                diff[name] = changes
    return diff


# ---------------------------------------------------------------------------
# Thought synthesis from before_utterances
# ---------------------------------------------------------------------------

def synthesize_thought(
    before_utterances: list[str],
    current_actor: dict | None,
    commands: list[str],
    combat_state: list[dict],
) -> str:
    """Build a thought string from player utterances and context."""
    parts = []

    if before_utterances:
        parts.append(" ".join(before_utterances))

    if not parts:
        if current_actor and combat_state:
            actor_name = current_actor.get("name", "I")
            num_enemies = sum(
                1 for a in combat_state
                if a.get("controller_id") != current_actor.get("controller_id")
            )
            parts.append(
                f"{actor_name}'s turn. {num_enemies} other combatants on the field."
            )

    if not parts:
        if commands:
            parts.append(f"Executing: {commands[0]}")
        else:
            parts.append("Assessing the situation.")

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Core turn → trajectory conversion
# ---------------------------------------------------------------------------

def convert_turn(
    turn: dict,
    session_id: str,
    turn_idx: int,
    global_counter: int,
) -> dict | None:
    """Convert one FIREBALL turn into a trajectory dict."""
    commands = turn.get("commands_norm", [])
    automation_results = turn.get("automation_results", [])
    if not commands and not automation_results:
        return None

    current_actor = turn.get("current_actor")
    combat_before = turn.get("combat_state_before", [])
    combat_after = turn.get("combat_state_after", [])
    caster_after = turn.get("caster_after")
    targets_after = turn.get("targets_after", [])
    before_utterances = turn.get("before_utterances", [])
    after_utterances = turn.get("after_utterances", [])

    trajectory_id = f"fireball_t_{global_counter:06d}"
    seed_input_id = f"{session_id}_{turn_idx}"
    task_type = classify_task_type(commands, current_actor is not None)
    difficulty = estimate_difficulty(turn)

    caster_id = "unknown"
    if current_actor:
        caster_id = current_actor.get("name", "unknown")
    elif caster_after:
        caster_id = caster_after.get("name", "unknown")

    user_input = {
        "character_id": caster_id,
        "turn_context": " ".join(before_utterances) if before_utterances else "",
        "combat_state": build_combat_summary(combat_before),
    }
    if current_actor:
        user_input["current_actor"] = actor_to_state_dict(current_actor)

    # --- Build trajectory steps ---
    steps = []
    step_num = 0

    # Step 1: assistant assesses / checks state (if combat state available)
    if combat_before and current_actor:
        step_num += 1
        steps.append({
            "step": step_num,
            "role": "assistant",
            "thought": synthesize_thought(
                before_utterances, current_actor, commands, combat_before
            ),
            "action": {
                "tool": "check_character_state",
                "args": {"character_id": caster_id},
            },
            "label": {"action_correct": True, "thought_quality": 0.7},
        })

        step_num += 1
        steps.append({
            "step": step_num,
            "role": "tool",
            "name": "check_character_state",
            "content": actor_to_state_dict(current_actor),
        })

    # Steps for each command + result pair
    for cmd_idx, cmd in enumerate(commands):
        parsed_action = parse_avrae_command(cmd)
        parsed_action["args"]["caster_id"] = caster_id

        thought = ""
        if cmd_idx == 0 and not steps:
            thought = synthesize_thought(
                before_utterances, current_actor, commands, combat_before
            )
        elif cmd_idx == 0 and steps:
            thought = f"Executing planned action: {cmd}"
        else:
            thought = f"Follow-up action: {cmd}"

        step_num += 1
        steps.append({
            "step": step_num,
            "role": "assistant",
            "thought": thought,
            "action": parsed_action,
            "label": {"action_correct": True, "thought_quality": 0.7},
        })

        result_text = automation_results[cmd_idx] if cmd_idx < len(automation_results) else ""
        tool_content: dict[str, Any] = {"result": result_text}

        state_diff = compute_state_diff(combat_before, combat_after)
        if cmd_idx == len(commands) - 1 and state_diff:
            tool_content["state_diff"] = state_diff

        if cmd_idx == len(commands) - 1 and caster_after:
            tool_content["caster_state"] = actor_to_state_dict(caster_after)
        if cmd_idx == len(commands) - 1 and targets_after:
            tool_content["targets"] = [actor_to_state_dict(t) for t in targets_after]

        step_num += 1
        steps.append({
            "step": step_num,
            "role": "tool",
            "name": parsed_action["tool"],
            "content": tool_content,
        })

    # End turn step
    if current_actor:
        if after_utterances:
            end_thought = " ".join(after_utterances)
        else:
            end_thought = "Action complete. Ending turn."
        step_num += 1
        steps.append({
            "step": step_num,
            "role": "assistant",
            "thought": end_thought,
            "action": {"tool": "end_turn", "args": {"character_id": caster_id}},
            "label": {"action_correct": True, "thought_quality": 0.6},
        })

    if not steps:
        return None

    # Usefulness gains: real values for assistant steps, None for tool steps
    usefulness = []
    for s in steps:
        if s["role"] == "assistant":
            if s.get("action", {}).get("tool") == "check_character_state":
                usefulness.append(1.5)
            elif s.get("action", {}).get("tool") == "end_turn":
                usefulness.append(0.3)
            else:
                usefulness.append(1.8)
        else:
            usefulness.append(None)

    has_outcome = bool(automation_results)

    return {
        "trajectory_id": trajectory_id,
        "path": "A",
        "seed_input_id": seed_input_id,
        "task_type": task_type,
        "difficulty": difficulty,
        "language": "en",
        "system_prompt": SYSTEM_PROMPT,
        "user_input": user_input,
        "trajectory": steps,
        "meta": {
            "construction_path": "production_filtered",
            "usefulness_gain_per_step": usefulness,
            "alternative_paths_count": 1,
            "outcome_correct": has_outcome,
            "outcome_match_to_seed": "exact" if has_outcome else "diverged",
            "source_session": session_id,
            "source_turn_index": turn_idx,
        },
    }


# ---------------------------------------------------------------------------
# File-level processing
# ---------------------------------------------------------------------------

def process_session_file(
    filepath: str,
    session_id: str,
    global_counter: int,
) -> tuple[list[dict], int]:
    """Process one session .jsonl file → list of trajectories."""
    trajectories = []
    with jsonlines.open(filepath) as reader:
        for turn_idx, turn in enumerate(reader):
            traj = convert_turn(turn, session_id, turn_idx, global_counter)
            if traj:
                trajectories.append(traj)
                global_counter += 1
    return trajectories, global_counter


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def list_session_files() -> list[str]:
    """List all filtered/*.jsonl filenames in the HuggingFace repo."""
    from huggingface_hub import list_repo_files
    all_files = list(list_repo_files(REPO_ID, repo_type="dataset"))
    return sorted(f for f in all_files if f.startswith("filtered/") and f.endswith(".jsonl"))


def download_single_file(filename: str) -> str:
    """Download one session file. Returns local path."""
    return hf_hub_download(repo_id=REPO_ID, filename=filename, repo_type="dataset")


def download_all_to_dir(cache_dir: str) -> str:
    """Bulk-download FIREBALL filtered/ files. Returns path to filtered/ dir."""
    print(f"Downloading FIREBALL dataset to {cache_dir}...")
    local_path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=cache_dir,
        allow_patterns=["filtered/*.jsonl"],
    )
    filtered_dir = os.path.join(local_path, "filtered")
    if not os.path.isdir(filtered_dir):
        print(f"ERROR: filtered/ directory not found at {filtered_dir}")
        sys.exit(1)
    n_files = len([f for f in os.listdir(filtered_dir) if f.endswith(".jsonl")])
    print(f"Downloaded {n_files} session files to {filtered_dir}")
    return filtered_dir


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert FIREBALL D&D dataset to trajectory JSONL format"
    )
    parser.add_argument(
        "--local-dir",
        default=None,
        help="Path to already-downloaded filtered/ directory",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Bulk-download all files here (needs ~8GB). If omitted, streams one file at a time.",
    )
    parser.add_argument(
        "--output",
        default="./data/path_a/fireball.jsonl",
        help="Output JSONL path (default: ./data/path_a/fireball.jsonl)",
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=None,
        help="Limit number of sessions to process (for testing)",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    if args.local_dir:
        _run_local(args)
    elif args.cache_dir:
        filtered_dir = download_all_to_dir(args.cache_dir)
        args.local_dir = filtered_dir
        _run_local(args)
    else:
        _run_streaming(args)


def _run_local(args):
    """Process from an already-downloaded local directory."""
    filtered_dir = args.local_dir
    if not os.path.isdir(filtered_dir):
        print(f"ERROR: {filtered_dir} does not exist")
        sys.exit(1)

    session_files = sorted(f for f in os.listdir(filtered_dir) if f.endswith(".jsonl"))
    if args.max_sessions:
        session_files = session_files[: args.max_sessions]

    print(f"Processing {len(session_files)} session files from {filtered_dir}...")

    global_counter = 0
    total_trajectories = 0

    with jsonlines.open(args.output, mode="w") as writer:
        for file_idx, filename in enumerate(session_files):
            session_id = filename.replace(".jsonl", "")
            filepath = os.path.join(filtered_dir, filename)

            try:
                trajectories, global_counter = process_session_file(
                    filepath, session_id, global_counter
                )
            except Exception as e:
                print(f"  ERROR processing {filename}: {e}")
                continue

            for traj in trajectories:
                writer.write(traj)
            total_trajectories += len(trajectories)

            if (file_idx + 1) % 100 == 0 or file_idx == len(session_files) - 1:
                print(
                    f"  [{file_idx + 1}/{len(session_files)}] "
                    f"{total_trajectories} trajectories written"
                )

    _write_stats(args.output, len(session_files), total_trajectories)


def _run_streaming(args):
    """Stream one file at a time from HuggingFace — low disk usage."""
    print("Listing session files on HuggingFace...")
    hf_files = list_session_files()
    if args.max_sessions:
        hf_files = hf_files[: args.max_sessions]
    print(f"Found {len(hf_files)} session files. Streaming one at a time...")

    global_counter = 0
    total_trajectories = 0

    with jsonlines.open(args.output, mode="w") as writer:
        for file_idx, hf_path in enumerate(hf_files):
            session_id = os.path.basename(hf_path).replace(".jsonl", "")

            try:
                local_path = download_single_file(hf_path)
                trajectories, global_counter = process_session_file(
                    local_path, session_id, global_counter
                )
            except Exception as e:
                print(f"  ERROR processing {hf_path}: {e}")
                continue

            for traj in trajectories:
                writer.write(traj)
            total_trajectories += len(trajectories)

            if (file_idx + 1) % 50 == 0 or file_idx == len(hf_files) - 1:
                print(
                    f"  [{file_idx + 1}/{len(hf_files)}] "
                    f"{total_trajectories} trajectories written"
                )

    _write_stats(args.output, len(hf_files), total_trajectories)


def _write_stats(output_path: str, n_sessions: int, n_trajectories: int):
    print(f"\nDone! {n_trajectories} trajectories → {output_path}")
    stats = {
        "total_sessions": n_sessions,
        "total_trajectories": n_trajectories,
        "output_file": output_path,
    }
    stats_path = output_path.replace(".jsonl", "_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Stats → {stats_path}")


if __name__ == "__main__":
    main()
