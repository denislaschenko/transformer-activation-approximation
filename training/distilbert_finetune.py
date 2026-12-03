
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from datasets import load_dataset
from transformers import (
    AttentionInterface,
    AttentionMaskInterface,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.masking_utils import eager_mask

from approximations.activations import custom_activation
from approximations.softmax import custom_softmax


MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"


def approximate_attention(
    module,
    query,
    key,
    value,
    attention_mask=None,
    scaling=None,
    dropout=0.0,
    **kwargs,
):
    if scaling is None:
        scaling = query.size(-1) ** -0.5

    scores = torch.matmul(query, key.transpose(-2, -1)) * scaling

    if attention_mask is not None:
        scores = scores + attention_mask

    weights = custom_softmax(scores, dim=-1)
    weights = F.dropout(weights, p=dropout, training=module.training)

    output = torch.matmul(weights, value)
    output = output.transpose(1, 2).contiguous()

    return output, weights


AttentionInterface.register("approx_softmax", approximate_attention)
AttentionMaskInterface.register("approx_softmax", eager_mask)


def load_model(mode):
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        attn_implementation="eager",
    )

    if mode in {"gelu", "both"}:
        for layer in model.distilbert.transformer.layer:
            layer.ffn.activation = custom_activation

    if mode in {"softmax", "both"}:
        model.set_attn_implementation("approx_softmax")

    return model


def load_data(tokenizer):
    dataset = load_dataset("nyu-mll/glue", "sst2")

    def tokenize(batch):
        return tokenizer(
            batch["sentence"],
            truncation=True,
            max_length=128,
        )

    train = dataset["train"].map(
        tokenize,
        batched=True,
        remove_columns=["sentence", "idx"],
    )

    validation = dataset["validation"].map(
        tokenize,
        batched=True,
        remove_columns=["sentence", "idx"],
    )

    return train, validation


def compute_metrics(prediction):
    logits = prediction.predictions
    labels = prediction.label_ids

    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": float(np.mean(predictions == labels)),
    }


def save_results(run_dir, config, before, after, history, train_metrics):
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2)
    )

    (run_dir / "history.json").write_text(
        json.dumps(history, indent=2)
    )

    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "before": before,
                "after": after,
                "train": train_metrics,
            },
            indent=2,
        )
    )

    csv_path = Path("results/experiments.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "run_id",
        "model",
        "task",
        "approximation",
        "seed",
        "phase",
        "steps",
        "accuracy",
        "validation_loss",
        "training_seconds",
    ]

    rows = []

    for phase, metrics, steps in [
        ("before", before, 0),
        ("after", after, config["steps"]),
    ]:
        rows.append(
            {
                "run_id": config["run_id"],
                "model": MODEL_ID,
                "task": "sst2",
                "approximation": config["approximation"],
                "seed": config["seed"],
                "phase": phase,
                "steps": steps,
                "accuracy": metrics["eval_accuracy"],
                "validation_loss": metrics["eval_loss"],
                "training_seconds": train_metrics.get("train_runtime"),
            }
        )

    exists = csv_path.exists() and csv_path.stat().st_size > 0

    with csv_path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)

        if not exists:
            writer.writeheader()

        writer.writerows(rows)


def run_experiment(args):
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = False

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    run_dir = Path("results") / f"{args.approx}_{args.seed}_{run_id}"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    train_dataset, validation_dataset = load_data(tokenizer)
    model = load_model(args.approx)

    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        max_steps=args.steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=2,
        weight_decay=0.01,
        eval_strategy="steps",
        eval_steps=50,
        logging_strategy="steps",
        logging_steps=50,
        save_strategy="no",
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        fp16=False,
        bf16=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )


    before = trainer.evaluate()

    if args.steps > 0:
        train_result = trainer.train()
        train_metrics = train_result.metrics
        after = trainer.evaluate()
    else:
        train_metrics = {}
        after = before

    config = {
        "run_id": run_id,
        "approximation": args.approx,
        "seed": args.seed,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
    }

    save_results(
        run_dir,
        config,
        before,
        after,
        trainer.state.log_history,
        train_result.metrics,
    )

    if args.save_model:
        torch.save(model.state_dict(), run_dir / "model_state.pt")

    print(json.dumps({
        "run_id": run_id,
        "accuracy_before": before["eval_accuracy"],
        "accuracy_after": after["eval_accuracy"],
        "loss_before": before["eval_loss"],
        "loss_after": after["eval_loss"],
        "recovery": before["eval_loss"] - after["eval_loss"],
    }, indent=2))


if __name__ == "__main__":
    print("Training script started")
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--approx",
        choices=["none", "gelu", "softmax", "both"],
        default="none",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--save-model", action="store_true")

    run_experiment(parser.parse_args())
