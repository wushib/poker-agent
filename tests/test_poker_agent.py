from __future__ import annotations

import copy
import unittest

from poker_agent.action_adapter import ActionAdapter
from poker_agent.domain import Card
from poker_agent.engine import HandEngine
from poker_agent.hand_eval import evaluate_seven
from poker_agent.policies import ScriptedPreflopPolicy
from poker_agent.replay import replay_and_verify, verify_model_visibility
from poker_agent.state_converter import PokerBenchStateConverter


def play_scripted_hand(hand_id: int, seed: int, button: int):
    engine = HandEngine(hand_id=hand_id, seed=seed, button_index=button)
    policy = ScriptedPreflopPolicy(seed + 1000)
    adapter = ActionAdapter()
    converter = PokerBenchStateConverter()
    while not engine.preflop_complete:
        state = engine.visible_state()
        if state.actor_seat == engine.model_seat:
            model_input = converter.convert(state)
            source = "model"
            input_dict = {"instruction": model_input.instruction, "input": model_input.input}
        else:
            source = "scripted_preflop"
            input_dict = None
        raw = policy.act(state)
        decision = adapter.adapt(raw, state.legal_actions)
        engine.apply_action(
            decision,
            source=source,
            model_input=input_dict,
            visible_state=state.audit_dict(),
        )
    return engine, engine.finish_hand()


class HandEvaluationTests(unittest.TestCase):
    def test_hand_ranking(self) -> None:
        straight_flush = tuple(Card(code[0], code[1]) for code in ("As", "Ks", "Qs", "Js", "Ts", "2c", "3d"))
        quads = tuple(Card(code[0], code[1]) for code in ("Ah", "Ad", "Ac", "As", "Kd", "2c", "3d"))
        wheel = tuple(Card(code[0], code[1]) for code in ("Ah", "2d", "3c", "4s", "5h", "Kd", "Qc"))
        self.assertGreater(evaluate_seven(straight_flush), evaluate_seven(quads))
        self.assertEqual(evaluate_seven(wheel)[:2], (4, 5))


class EngineTests(unittest.TestCase):
    def test_preflop_action_order(self) -> None:
        engine = HandEngine(hand_id=0, seed=7, button_index=3)
        adapter = ActionAdapter()
        observed = []
        while not engine.preflop_complete:
            state = engine.visible_state()
            observed.append(state.position)
            if len(observed) == 1:
                raw = next(
                    item.action.canonical
                    for item in state.legal_actions
                    if item.action.kind == "raise"
                )
            else:
                raw = "check" if any(item.action.kind == "check" for item in state.legal_actions) else "call"
            engine.apply_action(adapter.adapt(raw, state.legal_actions), source="test")
        self.assertEqual(observed, ["UTG", "HJ", "CO", "BTN", "SB", "BB"])

    def test_illegal_output_fallback_is_recorded(self) -> None:
        engine = HandEngine(hand_id=0, seed=11, button_index=3)
        state = engine.visible_state()
        self.assertEqual(state.actor_seat, "P0")
        decision = ActionAdapter().adapt("我选择跳舞", state.legal_actions)
        self.assertTrue(decision.used_fallback)
        self.assertEqual(decision.action.kind, "fold")
        engine.apply_action(
            decision,
            source="model",
            visible_state=state.audit_dict(),
            model_input={"instruction": "test", "input": "test"},
        )
        event = engine.events[-1]
        self.assertTrue(event.used_fallback)
        self.assertIn("兜底", event.fallback_reason or "")

    def test_many_hands_conserve_chips_and_replay(self) -> None:
        for hand_id in range(120):
            _, result = play_scripted_hand(hand_id, 10000 + hand_id, hand_id % 6)
            record = result.to_record()
            self.assertTrue(record["audit"]["chip_conservation"])
            self.assertTrue(record["audit"]["cards_unique"])
            replay_and_verify(record)

    def test_replay_detects_action_order_corruption(self) -> None:
        _, result = play_scripted_hand(0, 3001, 0)
        record = result.to_record()
        corrupted = copy.deepcopy(record)
        action = next(event for event in corrupted["events"] if event["event_type"] == "action")
        action["actor_seat"] = "corrupted-seat"
        with self.assertRaises(AssertionError):
            replay_and_verify(corrupted)

    def test_model_view_contains_no_hidden_or_future_cards(self) -> None:
        _, result = play_scripted_hand(0, 4242, 3)
        record = result.to_record()
        verify_model_visibility(record)
        model_events = [event for event in record["events"] if event["source"] == "model"]
        self.assertTrue(model_events)
        for event in model_events:
            self.assertEqual(event["visible_state"]["board"], [])
            self.assertEqual(len(event["visible_state"]["hole_cards"]), 2)


if __name__ == "__main__":
    unittest.main()
