"""Train and compare deep-only, gated, and local cross-attention fusion."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from fusion_models import build_model


ROOT = Path(__file__).resolve().parent.parent


class TokenDataset(Dataset):
    def __init__(self, visual, handcrafted, labels, indices, hand_mean, hand_std):
        self.visual = visual[indices]
        self.handcrafted = (handcrafted[indices] - hand_mean) / hand_std
        self.labels = labels[indices]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            self.visual[index].float(),
            self.handcrafted[index].float(),
            self.labels[index],
        )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    truth, predictions, probabilities = [], [], []
    for visual, handcrafted, labels in loader:
        logits = model(visual.to(device), handcrafted.to(device))
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        truth.append(labels.numpy())
    y_true = np.concatenate(truth)
    y_pred = np.concatenate(predictions)
    probas = np.concatenate(probabilities)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "y_true": y_true,
        "y_pred": y_pred,
        "probabilities": probas,
    }


def train_one(model, train_loader, val_loader, device, epochs, lr, weight_decay, patience):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_state, best_score, stale = None, -1.0, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for visual, handcrafted, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(visual.to(device), handcrafted.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        val = evaluate(model, val_loader, device)
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_accuracy": float(val["accuracy"]),
            "val_macro_f1": float(val["macro_f1"]),
        })
        if val["macro_f1"] > best_score:
            best_score = val["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default=str(ROOT / "models" / "fusion_tokens.pt"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["deep_only", "global_concat", "gated", "cross_attention"],
    )
    parser.add_argument("--output-dir", default=str(ROOT / "models" / "fusion_experiments"))
    parser.add_argument("--model-dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    set_seed(args.seed)

    payload = torch.load(args.features, map_location="cpu", weights_only=False)
    visual = payload["visual"]
    handcrafted = payload["handcrafted"].float()
    labels = payload["labels"]
    train_idx, val_idx, test_idx = payload["train_idx"], payload["val_idx"], payload["test_idx"]
    categories = payload["categories"]

    # Fit handcrafted normalization on training observations only.
    train_hand = handcrafted[train_idx]
    hand_mean = train_hand.mean(dim=(0, 1), keepdim=True)
    hand_std = train_hand.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)

    datasets = {
        "train": TokenDataset(visual, handcrafted, labels, train_idx, hand_mean, hand_std),
        "val": TokenDataset(visual, handcrafted, labels, val_idx, hand_mean, hand_std),
        "test": TokenDataset(visual, handcrafted, labels, test_idx, hand_mean, hand_std),
    }
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=name == "train",
            num_workers=0,
        )
        for name, dataset in datasets.items()
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    device = torch.device(args.device)
    for name in args.models:
        set_seed(args.seed)
        model = build_model(
            name,
            visual.shape[-1],
            handcrafted.shape[-1],
            len(categories),
            args.model_dim,
            args.heads,
            args.dropout,
            visual.shape[1],
        ).to(device)
        history = train_one(
            model,
            loaders["train"],
            loaders["val"],
            device,
            args.epochs,
            args.lr,
            args.weight_decay,
            args.patience,
        )
        test = evaluate(model, loaders["test"], device)
        report = classification_report(
            test["y_true"], test["y_pred"], target_names=categories, output_dict=True
        )
        model_dir = output_dir / name
        model_dir.mkdir(exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "hand_mean": hand_mean,
                "hand_std": hand_std,
                "args": vars(args),
                "model_name": name,
                "categories": categories,
            },
            model_dir / "best_model.pt",
        )
        np.savez_compressed(
            model_dir / "test_predictions.npz",
            y_true=test["y_true"],
            y_pred=test["y_pred"],
            probabilities=test["probabilities"],
        )
        result = {
            "test_accuracy": float(test["accuracy"]),
            "test_macro_f1": float(test["macro_f1"]),
            "confusion_matrix": confusion_matrix(test["y_true"], test["y_pred"]).tolist(),
            "classification_report": report,
            "history": history,
        }
        with open(model_dir / "results.json", "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        summary[name] = {
            "test_accuracy": result["test_accuracy"],
            "test_macro_f1": result["test_macro_f1"],
            "best_val_macro_f1": max(item["val_macro_f1"] for item in history),
            "epochs": len(history),
        }
        print(f"{name}: accuracy={test['accuracy']:.4f}, macro-F1={test['macro_f1']:.4f}")

    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
