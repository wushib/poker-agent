from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from .action_adapter import ActionAdapter
from .domain import UNITS_PER_BB
from .engine import HandEngine


def _bb_text_to_units(value: str) -> int:
    return int(Decimal(value) * UNITS_PER_BB)


def verify_model_visibility(record: dict[str, Any]) -> None:
    holes = record["private_audit"]["hole_cards"]
    board = set(record["board"])
    model_seat = record["model_seat"]
    own_cards = set(holes[model_seat])
    forbidden = {
        card
        for seat, cards in holes.items()
        if seat != model_seat
        for card in cards
    } | board
    for event in record["events"]:
        if event.get("source") != "model":
            continue
        visible = event.get("visible_state") or {}
        if set(visible.get("hole_cards", [])) != own_cards:
            raise AssertionError("模型可见手牌不是自身手牌")
        if visible.get("board"):
            raise AssertionError("preflop 模型看到了公共牌")
        prompt = (event.get("model_input") or {}).get("input", "")
        leaked = sorted(card for card in forbidden if card in prompt)
        if leaked:
            raise AssertionError(f"模型输入泄漏了隐藏/未来牌: {leaked}")


def replay_and_verify(record: dict[str, Any]) -> None:
    engine = HandEngine(
        hand_id=record["hand_id"],
        seed=record["seed"],
        button_index=record["button_index"],
        model_seat=record["model_seat"],
    )
    adapter = ActionAdapter()
    preflop_actions = [
        event
        for event in record["events"]
        if event["street"] == "preflop" and event["event_type"] == "action"
    ]
    for event in preflop_actions:
        state = engine.visible_state()
        if state.actor_seat != event["actor_seat"] or state.position != event["position"]:
            raise AssertionError(
                f"行动顺序不一致: expected={state.actor_seat}/{state.position}, "
                f"recorded={event['actor_seat']}/{event['position']}"
            )
        decision = adapter.adapt(event["action"], state.legal_actions)
        if decision.used_fallback:
            raise AssertionError(f"回放动作不再合法: {event['action']}")
        engine.apply_action(decision, source="replay")
        actual_pot = engine.events[-1].pot_after_bb
        if actual_pot != event["pot_after_bb"]:
            raise AssertionError(f"底池回放不一致: {actual_pot} != {event['pot_after_bb']}")
    replayed = engine.finish_hand().to_record()
    signature_fields = (
        "street",
        "event_type",
        "actor_seat",
        "position",
        "action",
        "amount_to_bb",
        "pot_after_bb",
        "stack_after_bb",
        "board",
    )
    original_signatures = [
        tuple(event.get(field) for field in signature_fields) for event in record["events"]
    ]
    replayed_signatures = [
        tuple(event.get(field) for field in signature_fields) for event in replayed["events"]
    ]
    if replayed_signatures != original_signatures:
        raise AssertionError("逐事件回放不一致")
    if replayed["board"] != record["board"]:
        raise AssertionError("公共牌回放不一致")
    if replayed["winners"] != record["winners"]:
        raise AssertionError("赢家回放不一致")
    if replayed["payouts_bb"] != record["payouts_bb"]:
        raise AssertionError("派奖回放不一致")
    if replayed["final_stacks_bb"] != record["final_stacks_bb"]:
        raise AssertionError("最终筹码回放不一致")
    if not record["audit"]["chip_conservation"] or not record["audit"]["cards_unique"]:
        raise AssertionError("原始记录审计未通过")
    verify_model_visibility(record)


def verify_file(path: str) -> int:
    verified = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                replay_and_verify(json.loads(line))
            except Exception as exc:
                raise AssertionError(f"第 {line_number} 条手牌回放失败: {exc}") from exc
            verified += 1
    if verified == 0:
        raise ValueError("回放文件为空")
    return verified


def main() -> None:
    parser = argparse.ArgumentParser(description="验证 Poker Agent JSONL 回放")
    parser.add_argument("path")
    args = parser.parse_args()
    count = verify_file(args.path)
    print(json.dumps({"verified_hands": count, "all_events_match": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
