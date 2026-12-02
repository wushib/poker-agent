from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Literal


POSITIONS = ("UTG", "HJ", "CO", "BTN", "SB", "BB")
RANKS = "23456789TJQKA"
SUITS = "cdhs"
UNITS_PER_BB = 1000


def to_units(bb: float | str | Decimal) -> int:
    value = Decimal(str(bb)) * UNITS_PER_BB
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def format_bb(units: int, suffix: bool = True) -> str:
    text = f"{units / UNITS_PER_BB:.1f}"
    return f"{text}bb" if suffix else text


@dataclass(frozen=True)
class Card:
    rank: str
    suit: str

    def __post_init__(self) -> None:
        if self.rank not in RANKS or self.suit not in SUITS:
            raise ValueError(f"非法牌: {self.rank}{self.suit}")

    @property
    def code(self) -> str:
        return f"{self.rank}{self.suit}"


ActionKind = Literal["fold", "check", "call", "raise", "allin"]


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    amount_to: int | None = None

    @property
    def canonical(self) -> str:
        if self.kind == "raise":
            if self.amount_to is None:
                raise ValueError("raise 缺少 amount_to")
            return f"raise {format_bb(self.amount_to)}"
        return self.kind


@dataclass(frozen=True)
class LegalAction:
    action: Action
    display: str


@dataclass
class SeatState:
    seat_id: str
    position: str
    stack: int
    hole_cards: tuple[Card, Card]
    folded: bool = False
    all_in: bool = False
    street_commit: int = 0
    total_commit: int = 0

    def public_dict(self) -> dict[str, Any]:
        return {
            "seat_id": self.seat_id,
            "position": self.position,
            "stack_bb": format_bb(self.stack, suffix=False),
            "folded": self.folded,
            "all_in": self.all_in,
            "street_commit_bb": format_bb(self.street_commit, suffix=False),
            "total_commit_bb": format_bb(self.total_commit, suffix=False),
        }


@dataclass(frozen=True)
class VisibleState:
    hand_id: int
    street: str
    actor_seat: str
    position: str
    hole_cards: tuple[Card, Card]
    board: tuple[Card, ...]
    history: tuple[str, ...]
    pot: int
    stack: int
    to_call: int
    legal_actions: tuple[LegalAction, ...]

    def audit_dict(self) -> dict[str, Any]:
        return {
            "hand_id": self.hand_id,
            "street": self.street,
            "actor_seat": self.actor_seat,
            "position": self.position,
            "hole_cards": [card.code for card in self.hole_cards],
            "board": [card.code for card in self.board],
            "history": list(self.history),
            "pot_bb": format_bb(self.pot, suffix=False),
            "stack_bb": format_bb(self.stack, suffix=False),
            "to_call_bb": format_bb(self.to_call, suffix=False),
            "legal_actions": [item.display for item in self.legal_actions],
        }


@dataclass(frozen=True)
class AdaptedDecision:
    action: Action
    raw_output: str
    normalized_output: str
    used_fallback: bool
    fallback_reason: str | None = None


@dataclass
class Event:
    seq: int
    street: str
    event_type: str
    actor_seat: str | None = None
    position: str | None = None
    action: str | None = None
    amount_to_bb: str | None = None
    pot_after_bb: str | None = None
    stack_after_bb: str | None = None
    source: str | None = None
    raw_output: str | None = None
    used_fallback: bool = False
    fallback_reason: str | None = None
    decision_latency_ms: float | None = None
    input_tokens: int | None = None
    input_truncated: bool = False
    board: list[str] = field(default_factory=list)
    model_input: dict[str, str] | None = None
    visible_state: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
