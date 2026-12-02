from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .action_adapter import ActionAdapter
from .engine import HandEngine
from .policies import ModelPolicy, ScriptedPreflopPolicy
from .replay import replay_and_verify
from .state_converter import PokerBenchStateConverter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行最小六人桌 Poker Agent")
    parser.add_argument("--model-dir", default="PokerSFT/final")
    parser.add_argument("--hands", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--model-seat", default="P0")
    parser.add_argument("--output", default="agent_runs/match.jsonl")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def run_match(
    model_dir: str,
    hands: int,
    seed: int,
    model_seat: str,
    output: str,
    overwrite: bool = False,
) -> dict[str, Any]:
    if hands <= 0:
        raise ValueError("hands 必须大于0")
    output_path = Path(output)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"输出文件已存在，请换路径或添加 --overwrite: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_policy = ModelPolicy(model_dir)
    scripted_policy = ScriptedPreflopPolicy(seed + 1)
    converter = PokerBenchStateConverter()
    adapter = ActionAdapter()
    action_counts: Counter[str] = Counter()
    total_fallbacks = 0
    total_model_actions = 0
    model_net_units = 0
    decision_latencies: list[float] = []
    input_truncations = 0

    with output_path.open("w", encoding="utf-8") as handle:
        for hand_offset in range(hands):
            hand_seed = seed + hand_offset
            engine = HandEngine(
                hand_id=hand_offset,
                seed=hand_seed,
                button_index=hand_offset % 6,
                model_seat=model_seat,
            )
            while not engine.preflop_complete:
                state = engine.visible_state()
                visible_audit = state.audit_dict()
                if state.actor_seat == model_seat:
                    converted = converter.convert(state)
                    decision_started = time.perf_counter()
                    raw = model_policy.act(converted)
                    decision_latency_ms = (time.perf_counter() - decision_started) * 1000
                    input_tokens = model_policy.last_input_tokens
                    input_truncated = model_policy.last_input_truncated
                    source = "model"
                    model_input = {"instruction": converted.instruction, "input": converted.input}
                    total_model_actions += 1
                    decision_latencies.append(decision_latency_ms)
                    input_truncations += int(input_truncated)
                else:
                    raw = scripted_policy.act(state)
                    source = "scripted_preflop"
                    model_input = None
                    decision_latency_ms = None
                    input_tokens = None
                    input_truncated = False
                decision = adapter.adapt(raw, state.legal_actions)
                if source == "model":
                    action_counts[decision.action.kind] += 1
                    total_fallbacks += int(decision.used_fallback)
                engine.apply_action(
                    decision,
                    source=source,
                    model_input=model_input,
                    visible_state=visible_audit,
                    decision_latency_ms=decision_latency_ms,
                    input_tokens=input_tokens,
                    input_truncated=input_truncated,
                )
            result = engine.finish_hand()
            record = result.to_record()
            replay_and_verify(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            model_net_units += result.final_stacks[model_seat] - result.config.starting_stack
            print(
                f"hand={hand_offset + 1}/{hands} position="
                f"{engine.seats[int(model_seat[1:])].position} "
                f"model_actions={result.audit['model_action_count']} "
                f"fallbacks={result.audit['fallback_count']} winners={result.winners}"
            )

    sorted_latencies = sorted(decision_latencies)
    p95_index = max(0, min(len(sorted_latencies) - 1, int(len(sorted_latencies) * 0.95 + 0.999) - 1)) if sorted_latencies else 0
    summary = {
        "hands": hands,
        "completed_hands": hands,
        "hand_completion_rate": 1.0,
        "abnormal_hands": 0,
        "seed": seed,
        "model_dir": model_dir,
        "model_seat": model_seat,
        "model_actions": total_model_actions,
        "model_fallbacks": total_fallbacks,
        "model_fallback_rate": total_fallbacks / total_model_actions if total_model_actions else 0.0,
        "model_raw_valid_rate": (
            (total_model_actions - total_fallbacks) / total_model_actions if total_model_actions else 0.0
        ),
        "average_decision_latency_ms": (
            sum(decision_latencies) / len(decision_latencies) if decision_latencies else None
        ),
        "p95_decision_latency_ms": sorted_latencies[p95_index] if sorted_latencies else None,
        "input_truncations": input_truncations,
        "model_action_counts": dict(action_counts),
        "model_net_bb": model_net_units / 1000,
        "all_hands_replay_verified": True,
        "output": str(output_path),
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    args = parse_args()
    run_match(
        model_dir=args.model_dir,
        hands=args.hands,
        seed=args.seed,
        model_seat=args.model_seat,
        output=args.output,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
