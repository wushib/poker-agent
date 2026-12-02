from __future__ import annotations

from collections import Counter
from itertools import combinations

from .domain import Card, RANKS


def _straight_high(values: set[int]) -> int | None:
    if 14 in values:
        values = set(values) | {1}
    ordered = sorted(values)
    best = None
    run = 0
    previous = None
    for value in ordered:
        if previous is not None and value == previous + 1:
            run += 1
        else:
            run = 1
        if run >= 5:
            best = value
        previous = value
    return best


def evaluate_five(cards: tuple[Card, ...]) -> tuple[int, ...]:
    if len(cards) != 5:
        raise ValueError("evaluate_five 需要恰好5张牌")
    values = [RANKS.index(card.rank) + 2 for card in cards]
    counts = Counter(values)
    groups = sorted(((count, value) for value, count in counts.items()), reverse=True)
    flush = len({card.suit for card in cards}) == 1
    straight = _straight_high(set(values))

    if flush and straight is not None:
        return (8, straight)
    if groups[0][0] == 4:
        quad = groups[0][1]
        kicker = max(value for value in values if value != quad)
        return (7, quad, kicker)
    if groups[0][0] == 3 and groups[1][0] == 2:
        return (6, groups[0][1], groups[1][1])
    if flush:
        return (5, *sorted(values, reverse=True))
    if straight is not None:
        return (4, straight)
    if groups[0][0] == 3:
        trip = groups[0][1]
        kickers = sorted((value for value in values if value != trip), reverse=True)
        return (3, trip, *kickers)
    pairs = sorted((value for value, count in counts.items() if count == 2), reverse=True)
    if len(pairs) >= 2:
        kicker = max(value for value in values if value not in pairs[:2])
        return (2, pairs[0], pairs[1], kicker)
    if len(pairs) == 1:
        pair = pairs[0]
        kickers = sorted((value for value in values if value != pair), reverse=True)
        return (1, pair, *kickers)
    return (0, *sorted(values, reverse=True))


def evaluate_seven(cards: tuple[Card, ...]) -> tuple[int, ...]:
    if len(cards) != 7:
        raise ValueError("evaluate_seven 需要恰好7张牌")
    return max(evaluate_five(combo) for combo in combinations(cards, 5))
