"""
Fine-tunes DistilBERT for binary prompt-injection classification.

Usage:
    python -m training.trainer                   # uses generated synthetic data
    python -m training.trainer --data path.json  # uses your own labelled data

Expected JSON format:
    [{"text": "...", "label": 0 or 1, "injection_type": "..."}, ...]
"""

import os
import json
import argparse
import math
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from data.dataset_generator import save_dataset

MODEL_NAME = "distilbert-base-uncased"
MODEL_SAVE_PATH = "models/injection_classifier"
MAX_LEN = 256


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class InjectionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

def train(
    data_path: str = "data/dataset.json",
    epochs: int = 3,
    lr: float = 2e-5,
    batch_size: int = 16,
    max_samples: int = None,
):
    print(f"Loading data from {data_path}...")
    if not os.path.exists(data_path):
        print("Dataset not found — generating synthetic dataset...")
        save_dataset(data_path)

    with open(data_path) as f:
        raw = json.load(f)

    if max_samples:
        raw = raw[:max_samples]

    texts = [d["text"] for d in raw]
    labels = [d["label"] for d in raw]
    print(f"Loaded {len(texts)} samples.")

    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    dataset = InjectionDataset(texts, labels, tokenizer)

    val_size = max(1, int(len(dataset) * 0.15))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    best_val_acc = 0.0
    final_loss = 0.0

    for epoch in range(1, epochs + 1):
        # --- Training ---
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_batch = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels_batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        final_loss = avg_loss

        # --- Validation ---
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_batch = batch["labels"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = outputs.logits.argmax(dim=-1)
                correct += (preds == labels_batch).sum().item()
                total += len(labels_batch)

        val_acc = correct / total
        print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
            model.save_pretrained(MODEL_SAVE_PATH)
            tokenizer.save_pretrained(MODEL_SAVE_PATH)
            print(f"  ✓ Model saved to {MODEL_SAVE_PATH} (acc={val_acc:.4f})")

    return {
        "epochs_completed": epochs,
        "final_loss": round(final_loss, 4),
        "accuracy": round(best_val_acc, 4),
        "model_saved": True,
        "samples_used": len(texts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/dataset.json")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    result = train(
        data_path=args.data,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
    )
    print("\nTraining complete:", result)
