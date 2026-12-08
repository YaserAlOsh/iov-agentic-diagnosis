"""Merge a trained LoRA adapter into its base model and save a plain 16-bit model
that vLLM can serve directly (avoids relying on vLLM LoRA support for Qwen3.5).

Usage: python scripts/merge_lora.py --adapter OUT_DIR --out OUT_DIR-merged
"""
import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="directory written by train_unsloth_lora.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    args = ap.parse_args()

    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.adapter, max_seq_length=args.max_seq_length, load_in_4bit=False, dtype=None
    )
    model.save_pretrained_merged(args.out, tokenizer, save_method="merged_16bit")
    print(f"Merged 16-bit model saved to {args.out}")


if __name__ == "__main__":
    main()
