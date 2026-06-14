import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME  = "xlm-roberta-base"
OUTPUT_DIR  = "./results"
NUM_LABELS  = 3
MAX_LENGTH  = 128
BATCH_SIZE  = 16
NUM_EPOCHS  = 5
LR          = 2e-5

# Map dataset labels (-1/0/1) to model indices (0/1/2)
LABEL_MAP   = {-1: 0, 0: 1, 1: 2}
LABEL_NAMES = ["Negative", "Neutral", "Positive"]
# ─────────────────────────────────────────────────────────────────────────────


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1":       f1_score(labels, preds, average="weighted"),
    }


if __name__ == "__main__":
    # 1. Load data
    print("Loading dataset...")
    df = pd.read_csv("train_ready_dataset.csv").dropna(subset=["cleaned_text", "sentiment"])
    df["label"] = df["sentiment"].map(LABEL_MAP)
    df = df[["cleaned_text", "label"]].rename(columns={"cleaned_text": "text"})
    print(f"Total samples: {len(df)}")
    print(df["label"].value_counts().to_string())

    # 2. Split
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )
    print(f"\nTrain: {len(train_df)}  |  Val: {len(val_df)}")

    # 3. Tokenise
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
        )

    # FIX: build datasets with "labels" column directly — avoids deprecated rename_column_
    train_df = train_df.rename(columns={"label": "labels"})
    val_df_model = val_df.rename(columns={"label": "labels"})

    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True))
    val_ds   = Dataset.from_pandas(val_df_model.reset_index(drop=True))

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds   = val_ds.map(tokenize, batched=True)

    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    val_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    # 4. Model
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    )

    # 5. Training args
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir="./logs",
        logging_steps=50,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    # 6. Trainer
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # 7. Train
    print("\nStarting training...")
    trainer.train()

    # 8. Evaluate
    print("\nFinal evaluation:")
    results = trainer.evaluate()
    for k, v in results.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # 9. Classification report
    preds_out   = trainer.predict(val_ds)
    pred_labels = np.argmax(preds_out.predictions, axis=-1)
    true_labels = val_df["label"].values   # use original val_df (has "label" not "labels")
    print("\nClassification report:")
    print(classification_report(true_labels, pred_labels, target_names=LABEL_NAMES))

    # 10. Save
    final_path = f"{OUTPUT_DIR}/final_model"
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"\nModel saved to: {final_path}")
    print("Update MODEL_PATH in app.py and predict.py to: ./results/final_model")