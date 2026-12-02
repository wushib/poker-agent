from __future__ import annotations

from dataclasses import dataclass

from .domain import VisibleState, format_bb


@dataclass(frozen=True)
class ModelInput:
    instruction: str
    input: str


class PokerBenchStateConverter:
    INSTRUCTION = "根据牌局信息选择动作，只输出动作及必要金额。"

    def convert(self, state: VisibleState) -> ModelInput:
        if state.street != "preflop":
            raise ValueError("当前 SFT 模型只接受 preflop 状态")
        history = "/".join(state.history)
        legal = "、".join(item.display for item in state.legal_actions)
        cards = "".join(card.code for card in state.hole_cards)
        text = (
            "游戏类型：六人桌无限注德州扑克。\n"
            f"位置：{state.position}\n"
            f"手牌：{cards}\n"
            f"历史动作：{history}\n"
            f"底池：{format_bb(state.pot, suffix=False)}\n"
            f"合法动作：{legal}"
        )
        return ModelInput(instruction=self.INSTRUCTION, input=text)
