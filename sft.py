"""Full-parameter supervised fine-tuning with SwanLab visualization."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint


IGNORE_INDEX = -100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="中文德州扑克全参数 SFT")
    parser.add_argument("--model-dir", default="WikiLLM/Weight")
    parser.add_argument(
        "--train-file", default="SFT_data/preflop_60k_train_sft_zh.jsonl"
    )
    parser.add_argument(
        "--eval-file", default="SFT_data/preflop_1k_test_sft_zh.jsonl"
    )
    parser.add_argument("--output-dir", default="PokerSFT")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    parser.add_argument(
        "--resume-from-checkpoint",
        nargs="?",
        const="auto",
        help="不带路径时自动恢复 output-dir 中的最新 checkpoint",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="显存充足时可关闭梯度检查点来提升速度",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="允许在 CPU 上训练（仅建议用于调试）",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只校验数据、模板和标签掩码，不启动训练",
    )
    parser.add_argument(
        "--swanlab-mode",
        choices=("online", "local", "offline", "disabled"),
        default="online",
    )
    parser.add_argument("--swanlab-project", default="poker-sft-zh")
    parser.add_argument("--swanlab-experiment", default="wikillm-full-sft")
    parser.add_argument("--swanlab-workspace")
    return parser.parse_args()


def check_paths(args: argparse.Namespace) -> None:
    for name in ("model_dir", "train_file", "eval_file"):
        path = Path(getattr(args, name))
        if not path.exists():
            raise FileNotFoundError(f"{name} 不存在: {path.resolve()}")


def load_tokenizer(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer 同时缺少 pad_token 和 eos_token")
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template:
        raise ValueError("tokenizer 缺少 chat_template，无法可靠构造 SFT 样本")
    tokenizer.padding_side = "right"
    return tokenizer


def build_preprocess_function(tokenizer: Any, max_length: int):
    if max_length <= 0:
        raise ValueError("max_length 必须大于 0")

    def preprocess(example: dict[str, str]) -> dict[str, list[int]]:
        missing = [key for key in ("instruction", "input", "output") if key not in example]
        if missing:
            raise ValueError(f"样本缺少字段: {missing}")

        prompt_messages = [
            {"role": "system", "content": str(example["instruction"]).strip()},
            {"role": "user", "content": str(example["input"]).strip()},
        ]
        answer = str(example["output"]).strip()
        if not answer:
            raise ValueError("output 不能为空")

        prompt_ids = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        full_ids = tokenizer.apply_chat_template(
            prompt_messages + [{"role": "assistant", "content": answer}],
            tokenize=True,
            add_generation_prompt=False,
        )

        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError("chat template 的 prompt 不是完整对话的前缀，无法安全掩码")

        # 当前预训练配置把 <|endoftext|> 设为 EOS，而模板以 <|im_end|> 结束。
        # 显式追加 EOS，让模型在推理时能使用 generation_config 正常停止。
        if tokenizer.eos_token_id is not None and (
            not full_ids or full_ids[-1] != tokenizer.eos_token_id
        ):
            full_ids.append(tokenizer.eos_token_id)

        if len(prompt_ids) >= max_length:
            raise ValueError(
                f"prompt 长度 {len(prompt_ids)} 已达到 max_length={max_length}，"
                "请增大 --max-length，不能截掉监督答案"
            )

        input_ids = full_ids[:max_length]
        labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids) : max_length]
        if not any(label != IGNORE_INDEX for label in labels):
            raise ValueError("截断后没有保留任何答案 token")

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    return preprocess


@dataclass
class SupervisedDataCollator:
    tokenizer: Any
    pad_to_multiple_of: int = 8

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_length = max(len(feature["input_ids"]) for feature in features)
        if self.pad_to_multiple_of:
            max_length = math.ceil(max_length / self.pad_to_multiple_of) * self.pad_to_multiple_of

        input_ids, attention_mask, labels = [], [], []
        for feature in features:
            padding_length = max_length - len(feature["input_ids"])
            input_ids.append(
                feature["input_ids"] + [self.tokenizer.pad_token_id] * padding_length
            )
            attention_mask.append(feature["attention_mask"] + [0] * padding_length)
            labels.append(feature["labels"] + [IGNORE_INDEX] * padding_length)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def prepare_datasets(args: argparse.Namespace, tokenizer: Any) -> DatasetDict:
    raw_datasets = load_dataset(
        "json",
        data_files={"train": args.train_file, "eval": args.eval_file},
    )
    if args.max_train_samples is not None:
        count = min(args.max_train_samples, len(raw_datasets["train"]))
        raw_datasets["train"] = raw_datasets["train"].select(range(count))
    if args.max_eval_samples is not None:
        count = min(args.max_eval_samples, len(raw_datasets["eval"]))
        raw_datasets["eval"] = raw_datasets["eval"].select(range(count))

    preprocess = build_preprocess_function(tokenizer, args.max_length)
    tokenized = raw_datasets.map(
        preprocess,
        remove_columns=raw_datasets["train"].column_names,
        desc="构造对话模板并掩码 prompt",
    )
    return tokenized


def print_validation_summary(datasets: DatasetDict, tokenizer: Any) -> None:
    train_lengths = [len(row) for row in datasets["train"]["input_ids"]]
    eval_lengths = [len(row) for row in datasets["eval"]["input_ids"]]
    sample = datasets["train"][0]
    answer_ids = [
        token_id
        for token_id, label in zip(sample["input_ids"], sample["labels"])
        if label != IGNORE_INDEX
    ]
    summary = {
        "train_samples": len(datasets["train"]),
        "eval_samples": len(datasets["eval"]),
        "train_token_length": {
            "min": min(train_lengths),
            "max": max(train_lengths),
            "mean": round(sum(train_lengths) / len(train_lengths), 2),
        },
        "eval_token_length": {
            "min": min(eval_lengths),
            "max": max(eval_lengths),
            "mean": round(sum(eval_lengths) / len(eval_lengths), 2),
        },
        "first_supervised_text": tokenizer.decode(answer_ids, skip_special_tokens=False),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def create_swanlab_callback(args: argparse.Namespace):
    if args.swanlab_mode == "disabled":
        return []
    try:
        from swanlab.integration.transformers import SwanLabCallback
    except ImportError as exc:
        raise RuntimeError(
            "未安装 SwanLab。请运行: python -m pip install -r requirements-sft.txt"
        ) from exc

    return [
        SwanLabCallback(
            project=args.swanlab_project,
            workspace=args.swanlab_workspace,
            experiment_name=args.swanlab_experiment,
            description="WikiLLM 中文德州扑克 preflop 全参数监督微调",
            mode=args.swanlab_mode,
            log_dir=str(Path(args.output_dir) / "swanlog"),
            tags=["SFT", "Qwen2", "poker", "Chinese"],
        )
    ]


def resolve_checkpoint(args: argparse.Namespace) -> str | None:
    if args.resume_from_checkpoint is None:
        return None
    if args.resume_from_checkpoint != "auto":
        checkpoint = Path(args.resume_from_checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(f"checkpoint 不存在: {checkpoint.resolve()}")
        return str(checkpoint)
    checkpoint = get_last_checkpoint(args.output_dir) if Path(args.output_dir).is_dir() else None
    if checkpoint is None:
        raise FileNotFoundError(f"{args.output_dir} 中没有可恢复的 checkpoint")
    return checkpoint


def main() -> None:
    args = parse_args()
    check_paths(args)
    set_seed(args.seed)

    tokenizer = load_tokenizer(args.model_dir)
    datasets = prepare_datasets(args, tokenizer)
    print_validation_summary(datasets, tokenizer)
    if args.validate_only:
        print("数据与标签掩码校验通过；未启动训练。")
        return

    use_cuda = torch.cuda.is_available()
    if not use_cuda and not args.allow_cpu:
        raise RuntimeError(
            "当前 PyTorch 不支持 CUDA。为防止误用 CPU 长时间训练，已停止。"
            "请按 SFT_README.md 重建 GPU 环境，或仅调试时添加 --allow-cpu。"
        )

    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    model_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        dtype=model_dtype,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=False,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        max_grad_norm=1.0,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        eval_on_start=True,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        logging_first_step=True,
        include_num_input_tokens_seen=True,
        include_tokens_per_second=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,
        tf32=use_cuda,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        dataloader_pin_memory=use_cuda,
        save_safetensors=True,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
    )

    effective_batch_size = (
        args.train_batch_size * args.gradient_accumulation_steps * training_args.world_size
    )
    print(
        f"device={'cuda' if use_cuda else 'cpu'}, dtype={model_dtype}, "
        f"effective_batch_size={effective_batch_size}"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["eval"],
        data_collator=SupervisedDataCollator(tokenizer),
        processing_class=tokenizer,
        callbacks=create_swanlab_callback(args),
    )
    train_result = trainer.train(resume_from_checkpoint=resolve_checkpoint(args))
    trainer.save_model(str(Path(args.output_dir) / "final"))
    tokenizer.save_pretrained(str(Path(args.output_dir) / "final"))
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()
    eval_metrics = trainer.evaluate()
    trainer.save_metrics("eval", eval_metrics)
    print(f"训练完成，最终模型保存在: {(Path(args.output_dir) / 'final').resolve()}")


if __name__ == "__main__":
    main()
