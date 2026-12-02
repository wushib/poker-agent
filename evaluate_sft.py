"""Evaluate a Poker SFT model by generating executable actions."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


KNOWN_ACTIONS = ("fold", "call", "check", "raise", "allin")
ACTION_PATTERN = re.compile(
    r"^(fold|call|check|allin|raise\s+\d+(?:\.\d+)?bb)$", re.IGNORECASE
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成动作并验收 Poker SFT 模型")
    parser.add_argument("--model-dir", default="PokerSFT/final")
    parser.add_argument("--test-file", default="SFT_data/preflop_1k_test_sft_zh.jsonl")
    parser.add_argument("--output-dir", default="PokerSFT/evaluation")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-samples", type=int)
    return parser.parse_args()


def normalize_output(text: str) -> str:
    text = text.split("<|im_end|>", 1)[0]
    text = text.split("<|endoftext|>", 1)[0]
    text = text.splitlines()[0] if text.splitlines() else text
    return " ".join(text.strip().lower().split())


def action_type(text: str) -> str:
    normalized = normalize_output(text)
    return normalized.split(" ", 1)[0] if normalized else "invalid"


def legal_actions_from_input(input_text: str) -> list[str]:
    for line in input_text.splitlines():
        if line.startswith("合法动作："):
            values = line.removeprefix("合法动作：").strip().rstrip("。")
            return [" ".join(value.strip().lower().split()) for value in values.split("、")]
    return []


def is_legal_prediction(prediction: str, legal_actions: list[str]) -> bool:
    prediction = normalize_output(prediction)
    if not ACTION_PATTERN.fullmatch(prediction):
        return False
    if prediction in ("fold", "call", "check", "allin"):
        return prediction in legal_actions
    amount = prediction.removeprefix("raise ")
    return prediction in legal_actions or amount in legal_actions


def load_jsonl(path: str, max_samples: int | None) -> list[dict[str, str]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if max_samples is not None and len(rows) >= max_samples:
                    break
    return rows


def macro_f1(
    confusion: dict[str, Counter[str]], labels: list[str]
) -> tuple[float, dict[str, dict[str, float]]]:
    per_class = {}
    for label in labels:
        true_positive = confusion[label][label]
        false_positive = sum(confusion[other][label] for other in confusion if other != label)
        false_negative = sum(count for pred, count in confusion[label].items() if pred != label)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(confusion[label].values()),
        }
    return sum(item["f1"] for item in per_class.values()) / len(labels), per_class


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.max_new_tokens <= 0:
        raise ValueError("batch-size 和 max-new-tokens 必须大于 0")

    rows = load_jsonl(args.test_file, args.max_samples)
    if not rows:
        raise ValueError("测试集为空")

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else (
        torch.float16 if use_cuda else torch.float32
    )
    device = torch.device("cuda" if use_cuda else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    model.eval()
    model.config.use_cache = True

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_ids = [tokenizer.eos_token_id]
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in stop_ids:
        stop_ids.append(im_end_id)

    predictions: list[dict[str, Any]] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            encoded_prompts = []
            for row in batch_rows:
                messages = [
                    {"role": "system", "content": row["instruction"].strip()},
                    {"role": "user", "content": row["input"].strip()},
                ]
                encoded_prompts.append(
                    {
                        "input_ids": tokenizer.apply_chat_template(
                            messages,
                            tokenize=True,
                            add_generation_prompt=True,
                        )
                    }
                )

            batch = tokenizer.pad(encoded_prompts, padding=True, return_tensors="pt").to(device)
            generated = model.generate(
                **batch,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_tokens = generated[:, batch["input_ids"].shape[1] :]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=False)

            for row, raw_prediction in zip(batch_rows, decoded):
                prediction = normalize_output(raw_prediction)
                target = normalize_output(row["output"])
                legal_actions = legal_actions_from_input(row["input"])
                pred_action = action_type(prediction)
                target_action = action_type(target)
                predictions.append(
                    {
                        "instruction": row["instruction"],
                        "input": row["input"],
                        "target": target,
                        "prediction": prediction,
                        "raw_prediction": raw_prediction,
                        "legal_actions": legal_actions,
                        "format_valid": bool(ACTION_PATTERN.fullmatch(prediction)),
                        "executable": is_legal_prediction(prediction, legal_actions),
                        "action_correct": pred_action == target_action,
                        "exact_match": prediction == target,
                        "target_action": target_action,
                        "predicted_action": pred_action,
                    }
                )
            print(f"已生成 {len(predictions)}/{len(rows)}", end="\r", flush=True)

    elapsed = time.perf_counter() - started
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for item in predictions:
        confusion[item["target_action"]][item["predicted_action"]] += 1
    target_actions = sorted({item["target_action"] for item in predictions})
    unknown_targets = set(target_actions) - set(KNOWN_ACTIONS)
    if unknown_targets:
        raise ValueError(f"测试集包含未知动作: {sorted(unknown_targets)}")
    macro_f1_value, per_class = macro_f1(confusion, target_actions)

    gold_raises = [item for item in predictions if item["target_action"] == "raise"]
    summary = {
        "model_dir": args.model_dir,
        "test_file": args.test_file,
        "samples": len(predictions),
        "device": str(device),
        "dtype": str(dtype),
        "elapsed_seconds": elapsed,
        "samples_per_second": len(predictions) / elapsed,
        "format_valid_rate": sum(item["format_valid"] for item in predictions) / len(predictions),
        "executable_rate": sum(item["executable"] for item in predictions) / len(predictions),
        "action_accuracy": sum(item["action_correct"] for item in predictions) / len(predictions),
        "exact_match_accuracy": sum(item["exact_match"] for item in predictions) / len(predictions),
        "raise_exact_match_accuracy": (
            sum(item["exact_match"] for item in gold_raises) / len(gold_raises) if gold_raises else None
        ),
        "macro_f1": macro_f1_value,
        "per_class": per_class,
        "confusion_matrix": {label: dict(confusion[label]) for label in target_actions},
        "prediction_counts": dict(Counter(item["predicted_action"] for item in predictions)),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    predictions_path = output_dir / "predictions.jsonl"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with predictions_path.open("w", encoding="utf-8") as handle:
        for item in predictions:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(" " * 40, end="\r")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"汇总: {summary_path.resolve()}")
    print(f"逐条结果: {predictions_path.resolve()}")


if __name__ == "__main__":
    main()
