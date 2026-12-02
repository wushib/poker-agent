from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any

from .domain import (
    POSITIONS,
    RANKS,
    SUITS,
    Action,
    AdaptedDecision,
    Card,
    Event,
    LegalAction,
    SeatState,
    VisibleState,
    format_bb,
    to_units,
)
from .hand_eval import evaluate_seven


@dataclass(frozen=True)
class EngineConfig:
    small_blind: int = to_units("0.5")
    big_blind: int = to_units("1.0")
    starting_stack: int = to_units("100.0")
    num_players: int = 6

    def to_dict(self) -> dict[str, Any]:
        return {
            "small_blind_bb": format_bb(self.small_blind, suffix=False),
            "big_blind_bb": format_bb(self.big_blind, suffix=False),
            "starting_stack_bb": format_bb(self.starting_stack, suffix=False),
            "num_players": self.num_players,
        }


@dataclass
class HandResult:
    hand_id: int
    seed: int
    button_index: int
    config: EngineConfig
    model_seat: str
    events: list[Event]
    hole_cards: dict[str, list[str]]
    board: list[str]
    payouts: dict[str, int]
    final_stacks: dict[str, int]
    winners: list[str]
    showdown_ranks: dict[str, tuple[int, ...]]
    audit: dict[str, Any]

    def to_record(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "hand_id": self.hand_id,
            "seed": self.seed,
            "button_index": self.button_index,
            "config": self.config.to_dict(),
            "model_seat": self.model_seat,
            "events": [event.to_dict() for event in self.events],
            "private_audit": {
                "visibility": "post_hand_audit_only",
                "hole_cards": self.hole_cards,
            },
            "board": self.board,
            "payouts_bb": {seat: format_bb(value, suffix=False) for seat, value in self.payouts.items()},
            "final_stacks_bb": {
                seat: format_bb(value, suffix=False) for seat, value in self.final_stacks.items()
            },
            "winners": self.winners,
            "showdown_ranks": {seat: list(rank) for seat, rank in self.showdown_ranks.items()},
            "audit": self.audit,
        }


class HandEngine:
    """Six-max 100bb NLHE preflop engine with deterministic postflop check-down."""

    def __init__(
        self,
        hand_id: int,
        seed: int,
        button_index: int,
        model_seat: str = "P0",
        config: EngineConfig | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        if self.config.num_players != 6:
            raise ValueError("PokerBench 对齐模式固定为六人桌")
        self.hand_id = hand_id
        self.seed = seed
        self.button_index = button_index % self.config.num_players
        self.model_seat = model_seat
        self.rng = random.Random(seed)
        self.deck = [Card(rank, suit) for rank in RANKS for suit in SUITS]
        self.rng.shuffle(self.deck)
        self.board: list[Card] = []
        self.burned: list[Card] = []
        self.events: list[Event] = []
        self.history: list[str] = []
        self.street = "preflop"
        self.finished = False
        self.result: HandResult | None = None

        self.seat_ids = [f"P{index}" for index in range(self.config.num_players)]
        if model_seat not in self.seat_ids:
            raise ValueError(f"未知 model_seat: {model_seat}")
        position_by_index = {
            self.button_index: "BTN",
            (self.button_index + 1) % 6: "SB",
            (self.button_index + 2) % 6: "BB",
            (self.button_index + 3) % 6: "UTG",
            (self.button_index + 4) % 6: "HJ",
            (self.button_index + 5) % 6: "CO",
        }
        dealt: dict[int, list[Card]] = {index: [] for index in range(6)}
        deal_order = [(self.button_index + offset) % 6 for offset in range(1, 7)]
        for _ in range(2):
            for index in deal_order:
                dealt[index].append(self.deck.pop())
        self.seats = [
            SeatState(
                seat_id=self.seat_ids[index],
                position=position_by_index[index],
                stack=self.config.starting_stack,
                hole_cards=(dealt[index][0], dealt[index][1]),
            )
            for index in range(6)
        ]

        self.current_bet = self.config.big_blind
        self.last_full_raise = self.config.big_blind
        self.raise_count = 0
        self.acted_since_full_raise: set[int] = set()
        self.pending: set[int] = set(range(6))
        self._post_blind((self.button_index + 1) % 6, self.config.small_blind, "small_blind")
        self._post_blind((self.button_index + 2) % 6, self.config.big_blind, "big_blind")
        self.current_actor = (self.button_index + 3) % 6
        self._assert_invariants()

    @property
    def pot(self) -> int:
        return sum(seat.total_commit for seat in self.seats)

    def _append_event(self, **kwargs: Any) -> Event:
        event = Event(seq=len(self.events), **kwargs)
        self.events.append(event)
        return event

    def _commit(self, seat_index: int, amount: int) -> None:
        seat = self.seats[seat_index]
        if amount < 0 or amount > seat.stack:
            raise ValueError("非法筹码提交")
        seat.stack -= amount
        seat.street_commit += amount
        seat.total_commit += amount
        if seat.stack == 0:
            seat.all_in = True

    def _post_blind(self, seat_index: int, amount: int, blind_name: str) -> None:
        self._commit(seat_index, amount)
        seat = self.seats[seat_index]
        self._append_event(
            street="preflop",
            event_type="blind",
            actor_seat=seat.seat_id,
            position=seat.position,
            action=blind_name,
            amount_to_bb=format_bb(seat.street_commit, suffix=False),
            pot_after_bb=format_bb(self.pot, suffix=False),
            stack_after_bb=format_bb(seat.stack, suffix=False),
            source="engine",
        )

    def active_indices(self) -> list[int]:
        return [index for index, seat in enumerate(self.seats) if not seat.folded]

    def actionable_indices(self) -> list[int]:
        return [
            index
            for index, seat in enumerate(self.seats)
            if not seat.folded and not seat.all_in
        ]

    def _round_to_half_bb(self, amount: int) -> int:
        half = self.config.big_blind // 2
        return max(half, int((amount + half // 2) // half) * half)

    def _preferred_raise_targets(self, seat_index: int) -> list[int]:
        seat = self.seats[seat_index]
        max_to = seat.street_commit + seat.stack
        minimum = self.current_bet + self.last_full_raise
        if max_to < minimum:
            return []

        if self.raise_count == 0 and self.current_bet == self.config.big_blind:
            limps = sum(1 for item in self.history if item.endswith("/call"))
            if seat.position == "BB" and limps == 1:
                raw_targets = [to_units("3.0"), to_units("5.0")]
            elif limps:
                raw_targets = [to_units(str(3.0 + limps))]
            else:
                open_sizes = {"UTG": "2.0", "HJ": "2.0", "CO": "2.3", "BTN": "2.5", "SB": "3.0", "BB": "3.0"}
                raw_targets = [to_units(open_sizes[seat.position])]
        else:
            multiplier = 3.25 if seat.position in ("SB", "BB") else 3.0
            raw_targets = [self._round_to_half_bb(int(self.current_bet * multiplier))]

        targets = []
        for raw in raw_targets:
            target = max(raw, minimum)
            if target < max_to and target not in targets:
                targets.append(target)
        return targets

    def legal_actions(self, seat_index: int | None = None) -> tuple[LegalAction, ...]:
        if self.finished or self.street != "preflop":
            return ()
        index = self.current_actor if seat_index is None else seat_index
        if index != self.current_actor:
            raise ValueError("只能查询当前行动玩家的合法动作")
        seat = self.seats[index]
        if seat.folded or seat.all_in:
            raise ValueError("当前玩家不可行动")
        to_call = max(0, self.current_bet - seat.street_commit)
        actions: list[LegalAction] = []
        can_raise = index not in self.acted_since_full_raise
        max_to = seat.street_commit + seat.stack
        # PokerBench uses an action abstraction rather than every technically legal
        # NLHE action: open limps are omitted except for SB, and all-in first appears
        # after two raises. Keep the model-facing set aligned with that abstraction.
        if can_raise and max_to > self.current_bet:
            if 2 <= self.raise_count <= 4:
                actions.append(LegalAction(Action("allin"), "allin"))
            for target in self._preferred_raise_targets(index):
                actions.append(LegalAction(Action("raise", target), format_bb(target)))
        if to_call == 0:
            actions.append(LegalAction(Action("check"), "check"))
        else:
            unopened = self.raise_count == 0 and self.current_bet == self.config.big_blind
            if unopened and seat.position != "SB":
                actions.append(LegalAction(Action("fold"), "fold"))
                return tuple(actions)
            actions.append(LegalAction(Action("call"), "call"))
        actions.append(LegalAction(Action("fold"), "fold"))
        return tuple(actions)

    def visible_state(self) -> VisibleState:
        seat = self.seats[self.current_actor]
        return VisibleState(
            hand_id=self.hand_id,
            street=self.street,
            actor_seat=seat.seat_id,
            position=seat.position,
            hole_cards=seat.hole_cards,
            board=tuple(self.board),
            history=tuple(self.history),
            pot=self.pot,
            stack=seat.stack,
            to_call=max(0, self.current_bet - seat.street_commit),
            legal_actions=self.legal_actions(),
        )

    def _next_pending_after(self, current: int) -> int | None:
        for offset in range(1, 7):
            candidate = (current + offset) % 6
            if candidate in self.pending:
                return candidate
        return None

    def apply_action(
        self,
        decision: AdaptedDecision,
        source: str,
        model_input: dict[str, str] | None = None,
        visible_state: dict[str, Any] | None = None,
        decision_latency_ms: float | None = None,
        input_tokens: int | None = None,
        input_truncated: bool = False,
    ) -> None:
        if self.finished or self.street != "preflop":
            raise RuntimeError("当前手牌不能继续执行 preflop 动作")
        actor = self.current_actor
        seat = self.seats[actor]
        legal = {item.action.canonical: item.action for item in self.legal_actions()}
        if decision.action.canonical not in legal:
            raise ValueError(f"动作不合法: {decision.action.canonical}; legal={list(legal)}")
        action = legal[decision.action.canonical]
        old_current_bet = self.current_bet
        was_full_raise = False

        self.pending.discard(actor)
        if action.kind == "fold":
            seat.folded = True
        elif action.kind == "check":
            if seat.street_commit != self.current_bet:
                raise ValueError("面对下注不能 check")
        elif action.kind == "call":
            self._commit(actor, min(seat.stack, self.current_bet - seat.street_commit))
        elif action.kind in ("raise", "allin"):
            target = action.amount_to if action.kind == "raise" else seat.street_commit + seat.stack
            if target is None or target <= seat.street_commit:
                raise ValueError("无效 raise-to 金额")
            self._commit(actor, target - seat.street_commit)
            if target > old_current_bet:
                raise_size = target - old_current_bet
                self.current_bet = target
                self.raise_count += 1
                if raise_size >= self.last_full_raise:
                    was_full_raise = True
                    self.last_full_raise = raise_size
                    self.acted_since_full_raise = {actor}
                    self.pending = {
                        index
                        for index in self.actionable_indices()
                        if index != actor
                    }
                else:
                    self.pending.update(
                        index
                        for index in self.actionable_indices()
                        if self.seats[index].street_commit < self.current_bet and index != actor
                    )
        else:
            raise AssertionError(action.kind)

        if not was_full_raise:
            self.acted_since_full_raise.add(actor)
        history_action = format_bb(action.amount_to) if action.kind == "raise" else action.kind
        self.history.extend([seat.position, history_action])
        self._append_event(
            street="preflop",
            event_type="action",
            actor_seat=seat.seat_id,
            position=seat.position,
            action=action.canonical,
            amount_to_bb=(
                format_bb(seat.street_commit, suffix=False)
                if action.kind in ("raise", "allin")
                else None
            ),
            pot_after_bb=format_bb(self.pot, suffix=False),
            stack_after_bb=format_bb(seat.stack, suffix=False),
            source=source,
            raw_output=decision.raw_output,
            used_fallback=decision.used_fallback,
            fallback_reason=decision.fallback_reason,
            decision_latency_ms=decision_latency_ms,
            input_tokens=input_tokens,
            input_truncated=input_truncated,
            model_input=model_input,
            visible_state=visible_state,
        )

        self.pending = {
            index for index in self.pending if not self.seats[index].folded and not self.seats[index].all_in
        }
        if len(self.active_indices()) <= 1 or not self.pending:
            self.current_actor = -1
        else:
            next_actor = self._next_pending_after(actor)
            if next_actor is None:
                raise RuntimeError("pending 非空但找不到下一行动玩家")
            self.current_actor = next_actor
        self._assert_invariants()

    @property
    def preflop_complete(self) -> bool:
        return self.current_actor == -1

    def _deal_board(self, street: str, count: int) -> None:
        self.burned.append(self.deck.pop())
        self.board.extend(self.deck.pop() for _ in range(count))
        self.street = street
        self._append_event(
            street=street,
            event_type="deal",
            action=f"deal_{count}",
            board=[card.code for card in self.board],
            pot_after_bb=format_bb(self.pot, suffix=False),
            source="engine",
        )

    def _record_check_round(self) -> None:
        if len(self.actionable_indices()) <= 1:
            return
        for offset in range(1, 7):
            index = (self.button_index + offset) % 6
            seat = self.seats[index]
            if seat.folded or seat.all_in:
                continue
            self._append_event(
                street=self.street,
                event_type="action",
                actor_seat=seat.seat_id,
                position=seat.position,
                action="check",
                pot_after_bb=format_bb(self.pot, suffix=False),
                stack_after_bb=format_bb(seat.stack, suffix=False),
                source="scripted_postflop_checkdown",
            )

    def _showdown_payouts(self) -> tuple[dict[int, int], dict[int, tuple[int, ...]], list[int]]:
        active = self.active_indices()
        ranks = {
            index: evaluate_seven(self.seats[index].hole_cards + tuple(self.board))
            for index in active
        }
        contributions = {index: seat.total_commit for index, seat in enumerate(self.seats)}
        levels = sorted({amount for amount in contributions.values() if amount > 0})
        payouts = {index: 0 for index in range(6)}
        previous = 0
        overall_winners: set[int] = set()
        remainder_order = [(self.button_index + offset) % 6 for offset in range(1, 7)]
        for level in levels:
            contributors = [index for index, amount in contributions.items() if amount >= level]
            pot_part = (level - previous) * len(contributors)
            eligible = [index for index in active if contributions[index] >= level]
            if not eligible:
                raise RuntimeError("边池没有可获奖玩家")
            best = max(ranks[index] for index in eligible)
            winners = [index for index in eligible if ranks[index] == best]
            overall_winners.update(winners)
            share, remainder = divmod(pot_part, len(winners))
            for index in winners:
                payouts[index] += share
            for index in remainder_order:
                if remainder == 0:
                    break
                if index in winners:
                    payouts[index] += 1
                    remainder -= 1
            previous = level
        return payouts, ranks, sorted(overall_winners)

    def finish_hand(self) -> HandResult:
        if self.finished:
            assert self.result is not None
            return self.result
        if not self.preflop_complete:
            raise RuntimeError("preflop 尚未结束")

        active = self.active_indices()
        showdown_ranks: dict[int, tuple[int, ...]] = {}
        if len(active) == 1:
            payouts = {index: 0 for index in range(6)}
            payouts[active[0]] = self.pot
            winners = active
        else:
            self._deal_board("flop", 3)
            self._record_check_round()
            self._deal_board("turn", 1)
            self._record_check_round()
            self._deal_board("river", 1)
            self._record_check_round()
            payouts, showdown_ranks, winners = self._showdown_payouts()

        total_pot = self.pot
        for index, amount in payouts.items():
            self.seats[index].stack += amount
        self.street = "showdown" if len(active) > 1 else "settled"
        self._append_event(
            street=self.street,
            event_type="settlement",
            action="payout",
            pot_after_bb="0.0",
            source="engine",
        )
        self.finished = True

        initial_total = self.config.starting_stack * 6
        final_total = sum(seat.stack for seat in self.seats)
        dealt_cards = [card.code for seat in self.seats for card in seat.hole_cards]
        dealt_cards += [card.code for card in self.board] + [card.code for card in self.burned]
        audit = {
            "initial_total_bb": format_bb(initial_total, suffix=False),
            "final_total_bb": format_bb(final_total, suffix=False),
            "pot_before_payout_bb": format_bb(total_pot, suffix=False),
            "chip_conservation": initial_total == final_total,
            "cards_unique": len(dealt_cards) == len(set(dealt_cards)),
            "fallback_count": sum(event.used_fallback for event in self.events),
            "model_action_count": sum(event.source == "model" for event in self.events),
        }
        if not audit["chip_conservation"] or not audit["cards_unique"]:
            raise RuntimeError(f"手牌审计失败: {audit}")

        self.result = HandResult(
            hand_id=self.hand_id,
            seed=self.seed,
            button_index=self.button_index,
            config=self.config,
            model_seat=self.model_seat,
            events=self.events,
            hole_cards={
                seat.seat_id: [card.code for card in seat.hole_cards] for seat in self.seats
            },
            board=[card.code for card in self.board],
            payouts={self.seats[index].seat_id: amount for index, amount in payouts.items() if amount},
            final_stacks={seat.seat_id: seat.stack for seat in self.seats},
            winners=[self.seats[index].seat_id for index in winners],
            showdown_ranks={
                self.seats[index].seat_id: rank for index, rank in showdown_ranks.items()
            },
            audit=audit,
        )
        return self.result

    def _assert_invariants(self) -> None:
        if any(seat.stack < 0 or seat.street_commit < 0 or seat.total_commit < 0 for seat in self.seats):
            raise RuntimeError("出现负筹码")
        for seat in self.seats:
            if seat.stack + seat.total_commit != self.config.starting_stack:
                raise RuntimeError(f"玩家筹码不守恒: {seat.seat_id}")
            if seat.all_in != (seat.stack == 0):
                raise RuntimeError(f"all-in 状态错误: {seat.seat_id}")
        expected_total = self.config.starting_stack * 6
        if sum(seat.stack for seat in self.seats) + self.pot != expected_total:
            raise RuntimeError("桌面筹码不守恒")
