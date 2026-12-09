#!/usr/bin/env python3
"""LoRA fine-tune Gemma 4 E2B on train/pairs.jsonl.

Without --run this only prints the model id. With --run it expects a CUDA
machine with unsloth, trl and datasets installed, loads unsloth/gemma-4-E2B-it,
and trains on at least 32 source/target rows. This script does not create or
download pairs.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MODEL_ID = "unsloth/gemma-4-E2B-it"
PAIRS_PATH = Path(__file__).resolve().parent / "pairs.jsonl"
MIN_PAIRS = 32


def load_pairs(path: Path = PAIRS_PATH) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"{path} is missing; add at least {MIN_PAIRS} source/target rows")

    rows: list[dict[str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        source = row.get("source") if isinstance(row, dict) else None
        target = row.get("target") if isinstance(row, dict) else None
        if not isinstance(source, str) or not isinstance(target, str):
            raise SystemExit(f"{path}:{line_number}: source and target must be strings")
        rows.append({"source": source, "target": target})

    if len(rows) < MIN_PAIRS:
        raise SystemExit(f"{path} has {len(rows)} rows; need at least {MIN_PAIRS}")
    return rows


def run_training() -> int:
    rows = load_pairs()

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel
    from unsloth.chat_templates import train_on_responses_only

    model, tokenizer = FastModel.from_pretrained(
        model_name=MODEL_ID,
        dtype=None,
        max_seq_length=2048,
        load_in_4bit=True,
        full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=8,
        lora_alpha=8,
        lora_dropout=0,
        bias="none",
        random_state=3407,
    )

    texts: list[str] = []
    for row in rows:
        messages = [
            {"role": "user", "content": row["source"]},
            {"role": "assistant", "content": row["target"]},
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        texts.append(text.removeprefix("<bos>"))

    dataset = Dataset.from_dict({"text": texts})
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        eval_dataset=None,
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            num_train_epochs=1,
            learning_rate=2e-4,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="linear",
            seed=3407,
            report_to="none",
            output_dir=str(Path(__file__).resolve().parent / "outputs"),
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
    )
    trainer.train()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Load the model and run LoRA training")
    args = parser.parse_args(argv)
    if not args.run:
        print(MODEL_ID)
        return 0
    return run_training()


if __name__ == "__main__":
    sys.exit(main())
