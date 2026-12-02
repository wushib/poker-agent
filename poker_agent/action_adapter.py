from __future__ import annotations

import re

from .domain import Action, AdaptedDecision, LegalAction, to_units


_RAISE_PATTERN = re.compile(r"^raise\s+(\d+(?:\.\d+)?)bb$", re.IGNORECASE)


class ActionAdapter:
    """Parse model text, validate it, and apply a deterministic fallback."""

    @staticmethod
    def normalize(text: str) -> str:
        text = text.split("<|im_end|>", 1)[0]
        text = text.split("<|endoftext|>", 1)[0]
        text = text.splitlines()[0] if text.splitlines() else text
        return " ".join(text.strip().lower().split())

    def adapt(self, raw_output: str, legal_actions: tuple[LegalAction, ...]) -> AdaptedDecision:
        normalized = self.normalize(raw_output)
        legal_by_canonical = {item.action.canonical: item.action for item in legal_actions}

        candidate = normalized
        match = _RAISE_PATTERN.fullmatch(normalized)
        if match:
            candidate = Action("raise", to_units(match.group(1))).canonical
        if candidate in legal_by_canonical:
            return AdaptedDecision(
                action=legal_by_canonical[candidate],
                raw_output=raw_output,
                normalized_output=normalized,
                used_fallback=False,
            )

        check = next((item.action for item in legal_actions if item.action.kind == "check"), None)
        if check is not None:
            fallback = check
            reason = f"非法输出 {normalized!r}；允许过牌，确定性兜底为 check"
        else:
            fold = next((item.action for item in legal_actions if item.action.kind == "fold"), None)
            if fold is None:
                raise RuntimeError("无 check 且无 fold，无法执行安全兜底")
            fallback = fold
            reason = f"非法输出 {normalized!r}；不允许过牌，确定性兜底为 fold"
        return AdaptedDecision(
            action=fallback,
            raw_output=raw_output,
            normalized_output=normalized,
            used_fallback=True,
            fallback_reason=reason,
        )
