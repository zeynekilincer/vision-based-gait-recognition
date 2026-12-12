
from pathlib import Path
import argparse
import csv
from collections import defaultdict

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC


def read_manifest(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))


def make_splits(rows, n_subjects, seed):
    by_subject = defaultdict(list)

    for row in rows:
        by_subject[row["subject"]].append(row)

    eligible = sorted(
        (s for s, entries in by_subject.items() if len(entries) >= 10), key=lambda s: int(s))

    if len(eligible) < n_subjects:
        raise ValueError(f"Only {len(eligible)} subjects have 10+ recordings; requested {n_subjects}")

    rng = np.random.default_rng(seed)
    selected = rng.choice(eligible, size=n_subjects, replace=False)

    splits = {"train": [], "val": [], "test": []}

    for subject in selected:
        entries = sorted(by_subject[subject], key=lambda r: r["gei"])

        indices = rng.permutation(len(entries))

        n_test = max(1, round(0.15 * len(entries)))
        n_val = max(1, round(0.15 * len(entries)))

        for ix in indices[:n_test]: 
            splits["test"].append(entries[ix])

        for ix in indices[n_test:n_test + n_val]: 
            splits["val"].append(entries[ix])

        for ix in indices[n_test + n_val:]: 
            splits["train"].append(entries[ix])

    return splits


def load_xy(root, records):
    images = []
    labels = []

    for record in records:
        path = root / record["gei"]

        if not path.exists():
            raise FileNotFoundError(f"Missing GEI: {path}")

        image = np.load(path, allow_pickle=False)

        if image.shape != (64, 64):
            raise ValueError(f"Expected (64, 64), got {image.shape}: {path}")

        images.append(image.astype(np.float32).reshape(-1))
        labels.append(record["subject"])

    return np.stack(images), np.asarray(labels)


def main():
    parser = argparse.ArgumentParser(
        description="Closed-set gait identification using RBF SVM and GEIs"
    )

    parser.add_argument("gei_root", type=Path,
        help="Folder containing gei_manifest.csv and GEI files")
    parser.add_argument("--subjects", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    root = args.gei_root.expanduser().resolve()
    out = root / "svm_rbf"
    out.mkdir(parents=True, exist_ok=True)

    # Read dataset metadata and create reproducible splits
    rows = read_manifest(root / "gei_manifest.csv")
    splits = make_splits(rows, args.subjects, args.seed)

    split_file = out / "splits.csv"     # Save train/validation/test assignments

    with split_file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", *rows[0].keys()])
        writer.writeheader()

        for partition, records in splits.items():
            for record in records:
                writer.writerow({"split": partition, **record})

    print(f"Selected identities: {args.subjects}; seed={args.seed}")

    for part in ("train", "val", "test"):
        identities = len(set(r["subject"] for r in splits[part]))
        print(f"  {part}: {len(splits[part])} recordings; {identities} identities")

    # Load training and validation GEIs
    # The test set is not loaded during tuning.
    X_train, y_train = load_xy(root, splits["train"])
    X_val, y_val = load_xy(root, splits["val"])

    print(f"\nFeature vectors: {X_train.shape}")
    print(f"Range: {X_train.min():.3f} to {X_train.max():.3f}")

    # Check input validity
    if not np.isfinite(X_train).all(): raise ValueError("Training features contain NaN or infinity")
    if not np.isfinite(X_val).all(): raise ValueError("Validation features contain NaN or infinity")

    print("Training data finite:", True)
    print("Validation data finite:", True)

    print("Empty training GEIs:", np.sum(X_train.max(axis=1) == 0))
    print("Empty validation GEIs:", np.sum(X_val.max(axis=1) == 0))

    # RBF SVM hyperparameter configurations
    C_values = [0.1, 1, 10]
    gamma_values = ["scale", 0.001, 0.01]

    tuning_results = []

    best_accuracy = -1
    best_f1 = -1
    best_model = None
    best_params = None

    # Train and evaluate each configuration
    for C in C_values:
        for gamma in gamma_values:
            print(f"\nTraining RBF SVM: C={C}, gamma={gamma}")

            model = SVC(kernel="rbf", C=C, gamma=gamma, cache_size=1000)

            # GEI values are already normalized to [0, 1]
            model.fit(X_train, y_train)

            train_pred = model.predict(X_train)
            val_pred = model.predict(X_val)

            train_acc = accuracy_score(y_train, train_pred)

            val_acc = accuracy_score(y_val, val_pred)

            val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0 )

            print(f"Train accuracy: {train_acc:.4f}")
            print(f"Val accuracy:   {val_acc:.4f}")
            print(f"Val macro F1:   {val_f1:.4f}")

            # Record this configuration for the final report
            tuning_results.append({"C": C, "gamma": gamma, "train_accuracy": train_acc,
                "val_accuracy": val_acc, "val_macro_f1": val_f1})

            # Select best model by validation accuracy. F1 to break accuracy ties.
            if (val_acc > best_accuracy or (val_acc == best_accuracy and val_f1 > best_f1)):
                best_accuracy = val_acc
                best_f1 = val_f1
                best_model = model
                best_params = (C, gamma)

    # Save the results of every hyperparameter combination
    with (out / "rbf_tuning_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f,
            fieldnames=["C", "gamma", "train_accuracy", "val_accuracy", "val_macro_f1"]
        )
        writer.writeheader()
        writer.writerows(tuning_results)

    # Report the selected configuration
    print(f"\nBest parameters: {best_params}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Best validation macro F1: {best_f1:.4f}")

    # Save the selected model
    joblib.dump(best_model, out / "best_rbf_svm.joblib")

    # Save validation predictions
    predictions = best_model.predict(X_val)

    with (out / "validation_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow(["subject_true", "subject_predicted", "condition", "gei"])

        for label, pred, rec in zip(
            y_val, predictions, splits["val"]
        ):
            writer.writerow([label, pred, rec["condition"], rec["gei"]])

    print(f"\nResults saved to: {out}")
    print(f"Best model: {out / 'best_rbf_svm.joblib'}")
    print("Test set has not been evaluated.")


if __name__ == "__main__":
    main()
