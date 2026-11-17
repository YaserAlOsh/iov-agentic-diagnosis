"""Fine-tune a Qwen instruct model with Unsloth LoRA on prepared chat JSONL.

Written for trl 1.15 (SFTConfig + processing_class). Loss is computed only on
the assistant answer (train_on_responses_only).
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--validation-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--max-steps", type=int, default=-1, help="-1 = full run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from unsloth import FastLanguageModel  # import first so Unsloth patches trl

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth.chat_templates import train_on_responses_only

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        dtype=None,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.0,
        bias="none",
        random_state=args.seed,
        use_gradient_checkpointing="unsloth",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    # Some multimodal-capable models return a processor; use its text tokenizer.
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)

    dataset = load_dataset(
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.validation_file)},
    )

    def to_text(example: dict) -> dict:
        return {
            "text": text_tok.apply_chat_template(
                example["messages"], tokenize=False, add_generation_prompt=False
            )
        }

    dataset = dataset.map(to_text, remove_columns=dataset["train"].column_names)
    print("EXAMPLE TEXT (tail):\n", dataset["train"][0]["text"][-600:])

    config = SFTConfig(
        output_dir=str(args.output_dir),
        dataset_text_field="text",
        max_length=args.max_seq_length,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=0.03,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        bf16=True,
        optim="adamw_8bit",
        seed=args.seed,
        packing=False,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        args=config,
    )
    # Mask the system/user tokens so loss is on the assistant JSON only (ChatML).
    # Qwen3.5's template writes an empty think block before the answer
    # (matching inference with enable_thinking=false); keep it out of the loss too.
    sample_text = dataset["train"][0]["text"]
    response_part = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if response_part not in sample_text:
        response_part = "<|im_start|>assistant\n"
    assert response_part in sample_text, "response marker not found in chat template output"
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part=response_part,
    )
    # Show exactly which tokens receive loss for the first example (must be the JSON only).
    labels = trainer.train_dataset[0]["labels"]
    ids = trainer.train_dataset[0]["input_ids"]
    trained = [t for t, l in zip(ids, labels) if l != -100]
    print("TRAINED-ON TOKENS (first example):\n", text_tok.decode(trained)[:600])
    print(f"loss tokens: {len(trained)} of {len(ids)}")
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved LoRA adapter and tokenizer to {args.output_dir}")


if __name__ == "__main__":
    main()
