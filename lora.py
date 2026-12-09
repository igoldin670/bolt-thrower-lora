"""Train and inspect a Qwen3.5 LoRA for raw lyric continuation."""

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, Trainer, TrainingArguments, set_seed

MODEL = "Qwen/Qwen3.5-0.8B-Base"
SEED = 42
MAX_LENGTH = 512


def load_songs(root, holdout):
    """Group by album and reject exact duplicates across the split."""
    folders = [folder for folder in sorted(root.iterdir()) if folder.is_dir()]
    if holdout not in {folder.name for folder in folders}:
        raise SystemExit(f"No holdout album {holdout!r} under {root}")

    train, validation, seen = [], [], set()
    for album in sorted(folders, key=lambda folder: folder.name != holdout):
        for path in sorted(album.glob("*.txt")):
            text = path.read_text(encoding="utf-8-sig").strip()
            key = tuple(words(text))
            if not key or key in seen:
                continue
            seen.add(key)
            (validation if album.name == holdout else train).append(text)

    if not train or not validation:
        raise SystemExit("Both train and holdout need at least one distinct, nonempty song.")
    return train, validation


def words(text):
    return re.findall(r"\w+", text.casefold())


def encode_songs(songs, tokenizer):
    for text in songs:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if any(token_id in tokenizer.all_special_ids for token_id in ids):
            raise SystemExit("Source text contains reserved model tokens.")
        for offset in range(0, len(ids), MAX_LENGTH - 1):
            chunk = ids[offset : offset + MAX_LENGTH - 1]
            if offset + len(chunk) == len(ids):
                chunk.append(tokenizer.eos_token_id)
            yield {"input_ids": chunk, "labels": chunk.copy()}


def train(args, tokenizer, model):
    model.config.text_config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules="all-linear",
            exclude_modules=r"model\.visual\..*",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output),
            num_train_epochs=1,
            learning_rate=1e-4,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            prediction_loss_only=True,
            logging_steps=10,
            disable_tqdm=True,
            save_strategy="no",
            report_to="none",
            seed=SEED,
        ),
        train_dataset=list(encode_songs(args.train, tokenizer)),
        eval_dataset=list(encode_songs(args.validation, tokenizer)),
    )
    with model.disable_adapter():
        before = trainer.evaluate()["eval_loss"]
    trainer.train()
    after = trainer.evaluate()["eval_loss"]

    trainer.save_model()
    metrics = {
        "model": MODEL,
        "holdout_album": args.holdout,
        "train_songs": len(args.train),
        "holdout_songs": len(args.validation),
        "base_eval_loss": before,
        "lora_eval_loss": after,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


@torch.inference_mode()
def compare(args, tokenizer, model):
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    inputs = tokenizer(args.prompt, add_special_tokens=False, return_tensors="pt").to("cuda")

    def continuation():
        set_seed(SEED)
        output = model.generate(
            **inputs, max_new_tokens=64, do_sample=True, temperature=0.8, top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
        return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    with model.disable_adapter():
        base = continuation()
    adapted = continuation()
    corpus = [words(song) for song in args.train + args.validation]
    for label, sample in (("Base", base), ("LoRA", adapted)):
        sample_words = words(sample)
        overlap = max(
            SequenceMatcher(None, song, sample_words, autojunk=False).find_longest_match().size
            for song in corpus
        )
        print(f"{label} ({overlap} consecutive words matching the corpus)\n{sample.strip()}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, required=True)
    common.add_argument("--holdout", default="those-once-loyal")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", parents=[common])
    training.add_argument("--output", type=Path, default=Path("runs/adapter"))
    comparison = commands.add_parser("compare", parents=[common])
    comparison.add_argument("--adapter", type=Path, default=Path("runs/adapter"))
    comparison.add_argument("--prompt", required=True)
    args = parser.parse_args()

    if not args.data.is_dir():
        parser.error(f"Dataset directory does not exist: {args.data}")
    if args.command == "train" and args.output.exists():
        parser.error(f"Output already exists: {args.output}. Use a fresh --output.")
    if args.command == "compare" and not (args.adapter / "adapter_config.json").is_file():
        parser.error(f"No saved adapter at {args.adapter}")
    args.train, args.validation = load_songs(args.data, args.holdout)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A CUDA GPU with BF16 support is required.")

    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
    if args.command == "train":
        train(args, tokenizer, model)
    else:
        compare(args, tokenizer, model)


if __name__ == "__main__":
    main()
