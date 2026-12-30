"""Fine-tune a causal LLM as a classifier with LoRA: python -m fnd.train_llama

Uses the same splits, labels and metrics as fnd.train_baselines.

With --fold K, trains without the K-th part of the training data and predicts
only that part. Together the folds give predictions for every training
statement from a model that never saw it, which fnd.hybrid learns from.
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from packaging.version import Version
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.model_selection import KFold
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
    EarlyStoppingCallback, Trainer, TrainingArguments, set_seed,
)

from fnd.data import SEED, TASKS, clean_statement, load_raw, targets
from fnd.evaluate import evaluate

DEFAULT_MODEL = "meta-llama/Llama-3.2-1B"
N_FOLDS = 5


class StatementDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.encodings["input_ids"][i],
            "attention_mask": self.encodings["attention_mask"][i],
            "labels": int(self.labels[i]),
        }


def pick_dtype():
    """T4 GPUs have no native bfloat16, so fall back to float16 there."""
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def load_model(name, labels, pad_token_id, dtype, lora_r):
    # The argument was renamed in transformers 4.56.
    dtype_arg = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
        **{dtype_arg: dtype},
    )
    model.config.pad_token_id = pad_token_id
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    # Mixed precision training needs the trainable weights in float32.
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    return model


def save_predictions(path, frame, rows, y_true, probs, labels):
    """Class probabilities per row, for error analysis and hybrid models.

    `rows` are the positions in the split returned by load_raw.
    """
    out = pd.DataFrame(probs, columns=[f"p_{label}" for label in labels])
    out.insert(0, "Statement", frame["Statement"].to_numpy())
    out.insert(1, "true", [labels[i] for i in y_true])
    out.insert(2, "predicted", [labels[i] for i in probs.argmax(axis=1)])
    out.insert(0, "row", rows)
    out.to_csv(path, index=False)


def train(args):
    if not torch.cuda.is_available() and not args.limit:
        raise SystemExit("No GPU found. A full run would take many hours on a CPU. "
                         "Turn on a GPU, or use --limit for a quick check.")
    print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    set_seed(SEED)
    labels = TASKS[args.task]
    suffix = "" if args.fold is None else f"_fold{args.fold}"
    out_dir = Path(args.out_dir or f"outputs/llama_{args.task}_{args.text}{suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = load_raw(args.data_dir)
    if args.limit:
        frames = {split: df.head(args.limit) for split, df in frames.items()}

    predict_splits = ("valid", "test")
    if args.fold is not None:
        folds = KFold(N_FOLDS, shuffle=True, random_state=SEED).split(frames["train"])
        fit, held = list(folds)[args.fold]
        full = frames["train"]
        frames = {"train": full.iloc[fit], "valid": frames["valid"], "held_out": full.iloc[held]}
        predict_splits = ("held_out",)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    y = {split: targets(df, args.task) for split, df in frames.items()}
    datasets = {}
    for split, df in frames.items():
        texts = df["Statement"].map(clean_statement) if args.text == "clean" else df["Statement"]
        datasets[split] = StatementDataset(texts, y[split], tokenizer, args.max_length)

    dtype = pick_dtype()
    model = load_model(args.model, labels, tokenizer.pad_token_id, dtype, args.lora_r)
    model.print_trainable_parameters()

    steps = math.ceil(len(datasets["train"]) / (args.batch_size * args.grad_accum)) * args.epochs
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out_dir / "checkpoints"),
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=0.01,
            warmup_steps=int(0.05 * steps),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=2 * args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            fp16=dtype == torch.float16,
            bf16=dtype == torch.bfloat16,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            save_only_model=True,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            logging_steps=50,
            report_to="none",
            seed=SEED,
        ),
        train_dataset=datasets["train"],
        eval_dataset=datasets["valid"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda p: {
            k: v for k, v in evaluate(p.label_ids, p.predictions.argmax(axis=1), labels).items()
            if k != "per_class"
        },
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()

    # The best epoch is chosen on validation; test is only used here, once.
    result = {"model": args.model, "task": args.task, "text": args.text}
    for split in predict_splits:
        logits = trainer.predict(datasets[split]).predictions
        if not np.isfinite(logits).all():
            raise RuntimeError(f"non-finite predictions on {split}; try a lower --lr")
        probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).numpy()
        result[split] = evaluate(y[split], probs.argmax(axis=1), labels)
        rows = held if split == "held_out" else np.arange(len(frames[split]))
        save_predictions(out_dir / f"{split}_predictions.csv", frames[split], rows, y[split], probs, labels)
        print(f"{args.task} {args.text} {split}: accuracy {result[split]['accuracy']:.3f}, "
              f"macro-F1 {result[split]['macro_f1']:.3f}")

    result["settings"] = vars(args)
    result["dtype"] = str(dtype)
    result["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    result["history"] = trainer.state.log_history
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    if args.fold is None:
        trainer.save_model(str(out_dir / "adapter"))
    shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
    print(f"Saved {out_dir}")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--task", choices=list(TASKS), default="six")
    parser.add_argument("--text", choices=["raw", "clean"], default="raw",
                        help="raw: original statement; clean: stop words removed, as in the course project")
    parser.add_argument("--data-dir", default="data/liar")
    parser.add_argument("--out-dir", help="default: outputs/llama_<task>_<text>")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--fold", type=int, choices=range(N_FOLDS),
                        help="hold out this part of the training data and predict it")
    parser.add_argument("--limit", type=int, help="use only the first N rows of each split, for a quick check")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
