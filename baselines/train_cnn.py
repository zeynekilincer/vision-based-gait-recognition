from pathlib import Path
import argparse
import csv
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score


def read_splits(path):
    if not path.exists(): raise FileNotFoundError(f"Cannot find {path}. Run the SVM first to save the splits.")
    
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    splits = {name: [r for r in rows if r["split"] == name]
              for name in ("train", "val", "test")}
    
    if not all(splits.values()): raise ValueError("Saved splits must contain train, val, and test rows")

    paths = [r["gei"] for r in rows]     # One saved GEI/recording must belong to one split only.
    
    if len(paths) != len(set(paths)): raise ValueError("A GEI appears more than once in the split file")

    train_ids = {r["subject"] for r in splits["train"]}
    for name in ("val", "test"):
        other_ids = {r["subject"] for r in splits[name]}
        if other_ids != train_ids: raise ValueError(f"{name} identities do not match train identities")
    return splits


def load_geis(root, records, id_to_index):
    images, labels = [], []
    for row in records:
        p = root / row["gei"]
        image = np.load(p, allow_pickle=False).astype(np.float32)

        if image.shape != (64, 64): raise ValueError(f"Bad GEI shape {image.shape}: {p}")
        if not np.isfinite(image).all(): raise ValueError(f"NaN or infinity in {p}")
        if image.min() < 0 or image.max() > 1.001: raise ValueError(f"Expected GEI values in [0,1]: {p}")

        images.append(image[None, :, :])  # (channels=1, height=64, width=64)
        labels.append(id_to_index[row["subject"]])

    x = torch.from_numpy(np.stack(images))
    y = torch.tensor(labels, dtype=torch.long)
    return TensorDataset(x, y)


class GaitCNN(nn.Module):
    def __init__(self, n_classes, depth=3):
        super().__init__()
        if depth not in (2, 3): raise ValueError("CNN depth must be 2 or 3")
        channels = [16, 32, 64][:depth]
        layers = []
        in_channels = 1
        for out_channels in channels:
            layers.extend([
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(2),])
            in_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(channels[-1] * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_classes),)

    def forward(self, x): return self.classifier(self.features(x))


def evaluate(model, loader, device, loss_fn):
    model.eval()
    correct_labels, predicted_labels = [], []
    total_loss = 0.0
    count = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            batch_loss = loss_fn(logits, labels)
            total_loss += batch_loss.item() * len(labels)
            count += len(labels)
            correct_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(logits.argmax(dim=1).cpu().tolist())
    acc = accuracy_score(correct_labels, predicted_labels)
    f1 = f1_score(correct_labels, predicted_labels, average="macro", zero_division=0)
    return total_loss / count, acc, f1, predicted_labels


def main():
    parser = argparse.ArgumentParser(description="GEI-based CNN identification")
    parser.add_argument("gei_root", type=Path)
    parser.add_argument("--split-file", type=Path, default=None,
                        help="Defaults to gei_root/svm_rbf/splits.csv")
    parser.add_argument("--depth", type=int, choices=[2, 3], default=3)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    root = args.gei_root.expanduser().resolve()
    split_file = (args.split_file.expanduser().resolve() if args.split_file
                  else root / "svm_rbf" / "splits.csv")
    splits = read_splits(split_file)
    class_names = sorted({r["subject"] for r in splits["train"]}, key=int)
    id_to_index = {name: i for i, name in enumerate(class_names)}
    
    print(f"Using saved split: {split_file}")
    print(f"Classes: {len(class_names)} | train: {len(splits['train'])} | "
          f"val: {len(splits['val'])} | reserved test: {len(splits['test'])}")

    train_data = load_geis(root, splits["train"], id_to_index)
    val_data = load_geis(root, splits["val"], id_to_index)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=0)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    print(f"Device: {device}")
    model = GaitCNN(n_classes=len(class_names), depth=args.depth).to(device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    output = root / "cnn_gei_depth3_adam_dropout01"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "best_cnn.pt"
    history = []
    best_acc, best_f1, best_epoch = -1.0, -1.0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss, total_train_count = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * len(labels)
            total_train_count += len(labels)

        train_loss, train_acc, train_f1, _ = evaluate(model, train_loader,
                                                     device, loss_fn)
        val_loss, val_acc, val_f1, _ = evaluate(model, val_loader,
                                               device, loss_fn)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "train_accuracy": train_acc, "train_macro_f1": train_f1,
                        "val_loss": val_loss, "val_accuracy": val_acc,
                        "val_macro_f1": val_f1})
        print(f"Epoch {epoch:02d} | train acc {train_acc:.2%} | "
              f"val acc {val_acc:.2%} | val macro F1 {val_f1:.4f} | "
              f"train loss {total_train_loss / total_train_count:.3f} | "
              f"val loss {val_loss:.3f}", flush=True)

        # Select by validation accuracy; macro F1 breaks ties.
        if (val_acc > best_acc or (val_acc == best_acc and val_f1 > best_f1)):
            best_acc, best_f1, best_epoch = val_acc, val_f1, epoch
            torch.save({"model_state_dict": model.state_dict(),
                        "class_names": class_names, "depth": args.depth,
                        "epoch": epoch, "val_accuracy": val_acc,
                        "val_macro_f1": val_f1}, checkpoint)
        elif epoch - best_epoch >= args.patience:
            print("Early stopping: validation accuracy did not improve.")
            break

    with (output / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    _, _, _, val_preds = evaluate(model, val_loader, device, loss_fn)
    
    with (output / "validation_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_true", "subject_predicted", "condition", "gei"])
        for row, pred_index in zip(splits["val"], val_preds):
            writer.writerow([row["subject"], class_names[pred_index],
                             row["condition"], row["gei"]])

    print(f"\nBest epoch: {best_epoch}; validation accuracy: {best_acc:.2%}; macro F1: {best_f1:.4f}")
    print(f"Results saved to: {output}")
    print("Test set has NOT been loaded or evaluated.")


if __name__ == "__main__":
    main()
