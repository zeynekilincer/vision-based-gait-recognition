#!/usr/bin/env python3

"""
Silhouette-sequence CNN with cross-entropy and batch-hard triplet loss.

References:
- OpenGait: https://github.com/ShiqiYu/OpenGait
- Torchvision similarity-learning example:
  https://github.com/pytorch/vision/blob/main/references/similarity/README.md

AI assistance was used for helper functions, debugging, and code organization.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import time
from collections import defaultdict
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset, DataLoader, Sampler


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_records(split_csv: Path, manifest_csv: Path) -> dict[str, list[dict[str, str]]]:
    #Read the EXISTING split, join its GEI paths to source silhouette paths.
    if not split_csv.is_file():
        raise FileNotFoundError(f"Original split not found: {split_csv}\n"
                                "Do not regenerate a different split for comparison.")
    rows = read_csv(split_csv)
    if not rows or not {"split", "subject", "gei", "condition"}.issubset(rows[0]):
        raise ValueError("Split CSV needs split, subject, condition, and gei columns")
    if any(r["split"] not in {"train", "val", "test"} for r in rows):
        raise ValueError("Unexpected split label")
    if len({r["gei"] for r in rows}) != len(rows):
        raise ValueError("Same GEI assigned more than once")
    # Existing split sometimes already has 'source' otherwise use the full manifest.
    
    if any(not r.get("source") for r in rows):
        if not manifest_csv.is_file(): raise FileNotFoundError(f"Manifest needed to identify -sil.pkl source: {manifest_csv}")
        manifest = {r["gei"]: r for r in read_csv(manifest_csv)}
        for r in rows:
            if r["gei"] not in manifest:
                raise ValueError(f"Split GEI missing from manifest: {r['gei']}")
            m = manifest[r["gei"]]
            if m["subject"] != r["subject"] or m["condition"] != r["condition"]:
                raise ValueError(f"Manifest mismatch for {r['gei']}")
            r["source"] = m["source"]
    parts = {p: [r for r in rows if r["split"] == p]
             for p in ("train", "val", "test")}
    if any(not p for p in parts.values()):
        raise ValueError("Train, validation and test must be nonempty")
    ids = {r["subject"] for r in parts["train"]}
    for part in ("val", "test"):
        if {r["subject"] for r in parts[part]} != ids:
            raise ValueError(f"{part} identity set differs from training set")
    return parts


class SilhouetteDataset(Dataset):

    def __init__(self, rows, raw_root, identities, frames, training=False,
                 width=64, random_flip=False):
        self.rows = rows
        self.root = Path(raw_root)
        self.ids = identities
        self.frames = frames
        self.training = training
        self.width = width
        self.random_flip = random_flip

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        path = self.root / row["source"]
        if not path.is_file(): raise FileNotFoundError(f"Missing original silhouette sequence: {path}")
        
        # The CCGR authors supply these serialized NumPy arrays. 
        with path.open("rb") as f:
            arr = np.asarray(pickle.load(f))
        if arr.ndim != 3 or arr.shape[1:] != (64, 64) or len(arr) == 0:
            raise ValueError(f"Expected nonempty (T,64,64), got {arr.shape}: {path}")
        t = len(arr)
        if self.training:
            # Sample without replacement when possible
            indices = np.sort(np.random.choice(t, self.frames, replace=t < self.frames))
        else:
            indices = np.linspace(0, t - 1, self.frames).astype(np.int64)
        x = arr[indices].astype(np.float32, copy=True)
        if x.max() > 1.0:
            x /= 255.0
        x = np.clip(x, 0, 1)
        # Preserve the source geometry by default. Center crop 64->44 if requested
        # this is not the official CCGR body-alignment preprocessing.
        if self.width == 44:
            x = x[:, :, 10:54]
        if self.training and self.random_flip and np.random.random() < 0.5:
            x = x[:, :, ::-1].copy()
        return torch.from_numpy(np.ascontiguousarray(x)), self.ids[row["subject"]]


class ConvBackbone(nn.Module):
    def __init__(self, depth=3, base=16):
        super().__init__()
        if depth not in (2, 3):
            raise ValueError("depth must be 2 or 3")
        channels = [base, base*2, base*4][:depth]
        layers = []
        in_ch = 1
        for out_ch in channels:
            layers.extend([nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                           nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
                           nn.MaxPool2d(2)])
            in_ch = out_ch
        self.layers = nn.Sequential(*layers)
        self.out_ch = channels[-1]

    def forward(self, x):
        return self.layers(x)

class SequenceGaitNet(nn.Module):
    def __init__(self, n_classes, backbone="plain", depth=3, base=16,
                 parts=4, embed_dim=64):
        super().__init__()
        if parts not in (1, 2, 4, 8):
            raise ValueError("parts must be 1,2,4,8")
        self.backbone = ConvBackbone(depth, base)
        self.parts = parts
        self.embed_dim = embed_dim
        c = self.backbone.out_ch
        # Independent learnable linear projection for each horizontal region.
        self.part_weights = nn.Parameter(torch.empty(parts, c, embed_dim))
        self.part_bias = nn.Parameter(torch.zeros(parts, embed_dim))
        nn.init.xavier_uniform_(self.part_weights)
        self.norm = nn.LayerNorm(parts*embed_dim)
        self.classifier = nn.Linear(parts*embed_dim, n_classes)

    def forward(self, x, return_embedding=False):
        # Input [B,T,H,W] -> treat every frame as a separate grayscale image.
        b, t, h, w = x.shape
        feat = self.backbone(x.reshape(b*t, 1, h, w))
        feat = feat.reshape(b, t, *feat.shape[1:]).amax(dim=1)  # [B,C,h',w']
        # Each region has max and mean spatial pooling, not HPP pyramid pooling.
        stripes = torch.tensor_split(feat, self.parts, dim=2)
        pooled = torch.stack([s.mean(dim=(2,3)) + s.amax(dim=(2,3))
                              for s in stripes], dim=1)  # [B,P,C]
        projected = torch.einsum("bpc,pce->bpe", pooled, self.part_weights)
        projected = projected + self.part_bias[None]
        representation = self.norm(projected.flatten(1))
        logits = self.classifier(representation)
        if return_embedding:
            return logits, F.normalize(representation, dim=1)
        return logits


def metrics(model, loader, device, classes, collect_predictions=True):
    model.eval()
    labels, predictions = [], []
    total_loss, total_samples = 0.0, 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += F.cross_entropy(logits, y, reduction="sum").item()
            total_samples += len(y)
            labels.extend(y.cpu().tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
    return dict(loss=total_loss/total_samples,
                accuracy=float(accuracy_score(labels, predictions)),
                macro_f1=float(f1_score(labels, predictions, average="macro",
                                        labels=list(range(len(classes))), zero_division=0))), predictions


def save_predictions(out, rows, preds, classes, prefix):
    with (out/f"{prefix}_predictions.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["subject_true", "subject_predicted", "condition", "source", "correct"])
        for r, p in zip(rows, preds):
            wr.writerow([r["subject"], classes[p], r["condition"], r["source"],
                         int(r["subject"] == classes[p])])
    by_condition = defaultdict(list)
    for r, p in zip(rows, preds):
        by_condition[r["condition"]].append(int(r["subject"] == classes[p]))
    with (out/f"{prefix}_by_condition.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["condition", "n", "correct", "accuracy"])
        for cond, successes in sorted(by_condition.items()):
            wr.writerow([cond, len(successes), sum(successes), sum(successes)/len(successes)])


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_loader(records, root, mapping, settings, train, batch_size):
    dataset = SilhouetteDataset(records, root, mapping, settings["frames"],
                                training=train, width=settings["width"],
                                random_flip=settings["flip"])
    return DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=0)

class IdentityBatchSampler(Sampler):
    """
    Each epoch runs ceil(dataset size / (P*K)) balanced batches. Some recordings
    may be resampled across an epoch. Recordings are distinct. 
    Triplets always have valid positives and negatives.
    """
    def __init__(self, rows, identities_per_batch=4, samples_per_identity=2):
        if identities_per_batch < 2 or samples_per_identity < 2:
            raise ValueError("Triplet sampling requires P>=2 and K>=2")
        by_id = defaultdict(list)
        for index, row in enumerate(rows):
            by_id[row["subject"]].append(index)
        if len(by_id) < identities_per_batch:
            raise ValueError("Insufficient unique identities for one balanced batch")
        if any(len(group) < samples_per_identity for group in by_id.values()):
            raise ValueError("Each identity needs >=K distinct training recordings")
        self.by_id = by_id
        self.identities = list(by_id)
        self.p = identities_per_batch
        self.k = samples_per_identity
        self.batches = math.ceil(len(rows) / (self.p * self.k))

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            people = np.random.choice(self.identities, self.p, replace=False)
            batch = []
            for identity in people:
                batch.extend(np.random.choice(self.by_id[identity], self.k, replace=False).tolist())
            yield batch


def batch_hard_triplet_loss(embeddings, identities, margin=0.2):
    """
    Hardest positive and negative per anchor, using cosine distance 1-cosine.
    Embeddings are L2-normalized by SequenceGaitNet(return_embedding=True).
    """
    cosine_distance = 1 - embeddings @ embeddings.T
    same = identities[:, None].eq(identities[None, :])
    eye = torch.eye(len(identities), device=identities.device, dtype=torch.bool)
    positive = same & ~eye
    negative = ~same
    if not positive.any().item() or not negative.any().item(): raise ValueError("Batch needs >=2 identities and >=2 samples per identity")
    hardest_positive = cosine_distance.masked_fill(~positive, float("-inf")).max(dim=1).values
    hardest_negative = cosine_distance.masked_fill(~negative, float("inf")).min(dim=1).values
    return F.relu(hardest_positive - hardest_negative + margin).mean()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_split_file(args, gei_root):
    return (args.split_file.expanduser().resolve() if args.split_file
            else gei_root / "svm_rbf" / "splits.csv")


def model_settings(args):
    """Keep the checkpoint settings and CLI options identical to the original."""
    return dict(
        backbone=args.backbone, depth=args.depth, base=args.base,
        parts=args.parts, embed_dim=args.embed_dim,
        frames=args.frames, width=args.width, flip=args.flip,
    )


def build_model(settings, n_classes, device):
    return SequenceGaitNet(n_classes, settings["backbone"], settings["depth"],
        settings["base"], settings["parts"], settings["embed_dim"],).to(device)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def dry_run(model, train_loader, device, triplet_weight, margin):
    """Check the real input, output, and backward pass without training."""
    x, y = next(iter(train_loader))
    print(f"Batch silhouettes {tuple(x.shape)}, labels {tuple(y.shape)}, "
          f"range [{x.min():.3f},{x.max():.3f}]")
    model.train()
    logits, embedding = model(x.to(device), return_embedding=True)
    loss = F.cross_entropy(logits, y.to(device))
    triplet = batch_hard_triplet_loss(embedding, y.to(device), margin)
    (loss + triplet_weight * triplet).backward()
    print(f"CE loss {loss.item():.4f}; triplet loss {triplet.item():.4f}")
    print(f"Logits {tuple(logits.shape)}, embedding {tuple(embedding.shape)}, "
          f"loss {loss.item():.4f}; backward pass OK")
    print("Dry run complete. No training results or test metrics produced.")


def train_one_epoch(model, loader, optimizer, device, triplet_weight, margin):
    """One optimization pass; return sample-weighted loss and online accuracy."""
    model.train()
    loss_sum, ce_sum, triplet_sum, n, correct = 0.0, 0.0, 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, embedding = model(x, return_embedding=True)
        ce = F.cross_entropy(logits, y)
        triplet = batch_hard_triplet_loss(embedding, y, margin)
        loss = ce + triplet_weight * triplet
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(y)
        ce_sum += ce.item() * len(y)
        triplet_sum += triplet.item() * len(y)
        n += len(y)
        correct += (logits.argmax(1) == y).sum().item()
    return loss_sum / n, correct / n, ce_sum / n, triplet_sum / n


def epoch_record(epoch, loss, train_accuracy, ce_loss, triplet_loss, val_stats, seconds):
    return dict(epoch=epoch, train_loss=loss, train_ce_loss=ce_loss, train_triplet_loss=triplet_loss, train_online_accuracy=train_accuracy,
        val_loss=val_stats["loss"], val_accuracy=val_stats["accuracy"],
        val_macro_f1=val_stats["macro_f1"], epoch_seconds=seconds,
    )


def print_epoch(entry):
    print(f"Epoch {entry['epoch']:02d} train_loss={entry['train_loss']:.3f} "
          f"train_acc_online={entry['train_online_accuracy']:.2%} "
          f"val_acc={entry['val_accuracy']:.2%} "
          f"val_f1={entry['val_macro_f1']:.4f} "
          f"time={entry['epoch_seconds']:.1f}s", flush=True)


def write_history(output_dir, history):
    with (output_dir / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def summarize_best(model, output_dir, settings, classes, records,
                   raw_root, batch_size, val_loader, device, best_epoch,
                   elapsed_seconds, parameter_count):
    #Evaluate the saved best checkpoint, not final-epoch weights
    checkpoint = torch.load(output_dir / "best.pt", map_location=device,
                            weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    val_stats, val_predictions = metrics(model, val_loader, device, classes)
    identity = {subject: i for i, subject in enumerate(classes)}
    train_eval_loader = build_loader(
        records["train"], raw_root, identity, settings, False, batch_size,
    )
    train_stats, _ = metrics(model, train_eval_loader, device, classes)
    save_predictions(output_dir, records["val"], val_predictions,
                     classes, "validation")
    summary = dict(
        best_epoch=best_epoch, training_accuracy=train_stats["accuracy"],
        training_macro_f1=train_stats["macro_f1"],
        validation_accuracy=val_stats["accuracy"],
        validation_macro_f1=val_stats["macro_f1"],
        parameter_count=parameter_count, elapsed_seconds=elapsed_seconds,
        checkpoint_megabytes=(output_dir / "best.pt").stat().st_size / 1e6,
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("BEST VALIDATION", json.dumps(summary, indent=2))
    print(f"Saved: {output_dir}")
    print("Reserved test sequences were NOT loaded. Do not tune using test data.")


def train(args):
    """Train with the original split, select by validation, and reserve test."""
    set_seed(args.seed)
    gei_root = args.gei_root.expanduser().resolve()
    raw_root = args.raw_root.expanduser().resolve()
    split_file = get_split_file(args, gei_root)
    records = read_records(split_file, gei_root / "gei_manifest.csv")
    classes = sorted({r["subject"] for r in records["train"]}, key=int)
    identity = {subject: i for i, subject in enumerate(classes)}
    settings = model_settings(args)
    if args.triplet_weight < 0 or args.triplet_margin < 0:
        raise ValueError("Triplet weight and margin must be nonnegative")

    train_dataset = SilhouetteDataset(records["train"], raw_root, identity,
                                      settings["frames"], training=True,
                                      width=settings["width"], random_flip=settings["flip"])
    sampler = IdentityBatchSampler(records["train"], args.identities_per_batch,
                                   args.samples_per_identity)
    if args.batch_size != args.identities_per_batch * args.samples_per_identity:
        raise ValueError("--batch-size must equal --identities-per-batch * --samples-per-identity")
    train_loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=0)
    val_loader = build_loader(records["val"], raw_root, identity,
                              settings, False, args.batch_size)
    device = get_device()
    model = build_model(settings, len(classes), device)
    parameters = count_parameters(model)
    print(f"Device {device}; records train={len(records['train'])} "
          f"val={len(records['val'])} reserved test={len(records['test'])}; "
          f"identities={len(classes)}")
    print(f"Model {args.backbone}; frames={args.frames}; parts={args.parts}; "
          f"trainable parameters={parameters:,}")
    if args.dry_run:
        dry_run(model, train_loader, device, args.triplet_weight, args.triplet_margin)
        return

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    output_dir = gei_root / "sequence_runs" / args.run_name
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Run folder already has files: {output_dir}. "
                              "Use a new --run-name.")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = dict(settings=settings, optimizer="AdamW", lr=args.lr,
                  weight_decay=args.weight_decay, seed=args.seed,
                  batch_size=args.batch_size, n_classes=len(classes),
                  split_file=str(split_file), params=parameters,
                  identities_per_batch=args.identities_per_batch,
                  samples_per_identity=args.samples_per_identity,
                  triplet_weight=args.triplet_weight, triplet_margin=args.triplet_margin)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))

    history = []
    best_acc, best_f1, best_epoch = -1.0, -1.0, 0
    begin = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        loss, online_accuracy, ce_loss, triplet_loss = train_one_epoch(
            model, train_loader, optimizer, device, args.triplet_weight,
            args.triplet_margin)
        val_stats, _ = metrics(model, val_loader, device, classes)
        entry = epoch_record(epoch, loss, online_accuracy, ce_loss, triplet_loss, val_stats,
                             time.perf_counter() - start)
        history.append(entry)
        print_epoch(entry)

        score = (entry["val_accuracy"], entry["val_macro_f1"])
        if score > (best_acc, best_f1):
            best_acc, best_f1 = score
            best_epoch = epoch
            torch.save(dict(state_dict=model.state_dict(), settings=settings,
                            classes=classes, epoch=epoch,
                            val_accuracy=best_acc, val_macro_f1=best_f1,
                            parameter_count=parameters),
                       output_dir / "best.pt")
        if epoch - best_epoch >= args.patience:
            print("Early stopping: no validation improvement.")
            break

    write_history(output_dir, history)
    summarize_best(model, output_dir, settings, classes, records,
                   raw_root, args.batch_size, val_loader, device,
                   best_epoch, time.perf_counter() - begin, parameters)


def test(args):

    gei_root = args.gei_root.expanduser().resolve()
    split_file = get_split_file(args, gei_root)
    records = read_records(split_file, gei_root / "gei_manifest.csv")
    device = get_device()
    checkpoint = args.checkpoint.expanduser().resolve()
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    classes, settings = saved["classes"], saved["settings"]
    identity = {subject: i for i, subject in enumerate(classes)}
    if set(identity) != {r["subject"] for r in records["train"]}:
        raise ValueError("Current split identities differ from checkpoint identities")
    model = build_model(settings, len(classes), device)
    model.load_state_dict(saved["state_dict"])
    loader = build_loader(records["test"], args.raw_root.expanduser().resolve(),
                          identity, settings, False, args.batch_size)
    output_dir = checkpoint.parent
    if (output_dir / "test_metrics.json").exists() and not args.overwrite:
        raise FileExistsError("Test already evaluated. Use --overwrite only if explicitly intended.")
    scores, predictions = metrics(model, loader, device, classes)
    save_predictions(output_dir, records["test"], predictions, classes, "test")
    (output_dir / "test_metrics.json").write_text(json.dumps(scores, indent=2))
    print("FINAL HELD-OUT TEST", json.dumps(scores, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "test"):
        sub = subs.add_parser(command)
        sub.add_argument("--raw-root", type=Path, required=True,
                         help="CCGR-MINI folder containing original -sil.pkl files")
        sub.add_argument("--gei-root", type=Path, required=True,
                         help="GEI output folder containing svm_rbf/splits.csv")
        sub.add_argument("--split-file", type=Path, default=None)
        sub.add_argument("--batch-size", type=int, default=8)
        if command == "train":
            sub.add_argument("--run-name", default="seq16_plain_parts4")
            sub.add_argument("--frames", type=int, default=16)
            sub.add_argument("--backbone", choices=["plain"], default="plain")
            sub.add_argument("--depth", choices=[2, 3], type=int, default=3)
            sub.add_argument("--base", type=int, default=16)
            sub.add_argument("--parts", type=int, choices=[1, 2, 4, 8],
                             default=4)
            sub.add_argument("--embed-dim", type=int, default=64)
            sub.add_argument("--width", type=int, choices=[44, 64],
                             default=64)
            sub.add_argument("--flip", action="store_true")
            sub.add_argument("--epochs", type=int, default=25)
            sub.add_argument("--patience", type=int, default=7)
            sub.add_argument("--lr", type=float, default=3e-4)
            sub.add_argument("--weight-decay", type=float, default=1e-4)
            sub.add_argument("--seed", type=int, default=42)
            sub.add_argument("--triplet-weight", type=float, default=0.5)
            sub.add_argument("--triplet-margin", type=float, default=0.2)
            sub.add_argument("--identities-per-batch", type=int, default=4)
            sub.add_argument("--samples-per-identity", type=int, default=2)
            sub.add_argument("--dry-run", action="store_true")
        else:
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "train":
        train(args)
    else:
        test(args)


if __name__ == "__main__":
    main()
