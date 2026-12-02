from __future__ import annotations

import random
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .domain import LegalAction, VisibleState, to_units
from .state_converter import ModelInput


class ModelPolicy:
    def __init__(self, model_dir: str, max_new_tokens: int = 16) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = (
            torch.bfloat16
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if self.device.type == "cuda" else torch.float32)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype=dtype,
        ).to(self.device)
        self.model.eval()
        self.model.config.use_cache = True
        self.max_new_tokens = max_new_tokens
        self.last_input_tokens = 0
        self.last_input_truncated = False
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.stop_ids = [self.tokenizer.eos_token_id]
        if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in self.stop_ids:
            self.stop_ids.append(im_end_id)

    def act(self, model_input: ModelInput) -> str:
        messages = [
            {"role": "system", "content": model_input.instruction},
            {"role": "user", "content": model_input.input},
        ]
        input_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(self.device)
        self.last_input_tokens = int(input_ids.shape[1])
        # Do not silently discard game history. The model context is large enough
        # for v1 hands; the dashboard still records this explicit audit field.
        self.last_input_truncated = False
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            generated = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                eos_token_id=self.stop_ids,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.decode(
            generated[0, input_ids.shape[1] :],
            skip_special_tokens=False,
        )


class ScriptedPreflopPolicy:
    """Simple deterministic-strength policy for non-model seats."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    @staticmethod
    def _strength(state: VisibleState) -> int:
        rank_value = {rank: index + 2 for index, rank in enumerate("23456789TJQKA")}
        first, second = state.hole_cards
        high = max(rank_value[first.rank], rank_value[second.rank])
        low = min(rank_value[first.rank], rank_value[second.rank])
        score = high * 4 + low
        if first.rank == second.rank:
            score += 55 + high * 2
        if first.suit == second.suit:
            score += 7
        if abs(rank_value[first.rank] - rank_value[second.rank]) <= 2:
            score += 4
        return score

    def act(self, state: VisibleState) -> str:
        legal_by_kind: dict[str, list[LegalAction]] = {}
        for item in state.legal_actions:
            legal_by_kind.setdefault(item.action.kind, []).append(item)
        strength = self._strength(state)
        raises = legal_by_kind.get("raise", [])

        if raises and strength >= 105:
            return raises[-1].action.canonical
        if "check" in legal_by_kind:
            if raises and strength >= 80 and self.rng.random() < 0.55:
                return raises[0].action.canonical
            return "check"
        if "call" in legal_by_kind:
            affordable = state.to_call <= to_units("4.0")
            if strength >= 72 or (affordable and strength >= 52):
                return "call"
            return "fold"
        return "fold"


class FixedOutputPolicy:
    """Test helper that always emits the same raw string."""

    def __init__(self, output: str) -> None:
        self.output = output

    def act(self, _: Any) -> str:
        return self.output
