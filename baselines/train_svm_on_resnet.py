#!/usr/bin/env python3
"""
Train SVM on GEI ResNet-18 features extracted from a saved checkpoint.
Requires a checkpoint created by train_resnet_gei.py and same saved splits.
"""

from __future__ import annotations
import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from train_resnet_gei import read_splits, load_geis, prepare_batch


def extract_features(model, loader, device, image_size):
    vectors = []
    model.eval()
    with torch.inference_mode():
        for images, _labels in loader:
            images = prepare_batch(images.to(device), image_size)
            features = model(images)
            vectors.append(features.cpu().numpy())
    return np.concatenate(vectors, axis=0)


def main():
    ap = argparse.ArgumentParser(description='Compare SVM classifiers on fine-tuned ResNet-18 GEI features')
    ap.add_argument('gei_root', type=Path)
    ap.add_argument('--checkpoint', type=Path, default=None)
    ap.add_argument('--split-file', type=Path, default=None)
    ap.add_argument('--batch-size', type=int, default=32)
    args = ap.parse_args()

    root = args.gei_root.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else root / 'resnet18_gei' / 'best_resnet18.pt'
    split_file = args.split_file.expanduser().resolve() if args.split_file else root / 'svm_rbf' / 'splits.csv'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    classes = saved['class_names']
    class_index = {name: i for i, name in enumerate(classes)}
    image_size = saved['image_size']
    splits = read_splits(split_file)

    if {r['subject'] for r in splits['train']} != set(classes):raise ValueError('The split classes do not match the saved ResNet checkpoint')
    
    train_dataset = load_geis(root, splits['train'], class_index)
    val_dataset = load_geis(root, splits['val'], class_index)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(saved['model_state_dict'])
    model.fc = nn.Identity()  # Stop just before the final 100-way classifier.
    model = model.to(device).eval()

    print(f'Loaded checkpoint from epoch {saved["epoch"]} (val acc {saved["validation_accuracy"]:.2%})')
    print(f'Extracting 512 features per GEI using {device}; test partition is not loaded.')
    
    X_train = extract_features(model, train_loader, device, image_size)
    X_val = extract_features(model, val_loader, device, image_size)
    y_train = np.asarray([r['subject'] for r in splits['train']])
    y_val = np.asarray([r['subject'] for r in splits['val']])
    
    print(f'Features: train {X_train.shape}; val {X_val.shape}')

    out = root / 'resnet18_svm'
    out.mkdir(exist_ok=True)
    configs = [('linear', 0.1), ('linear', 1.0), ('linear', 10.0),
        ('rbf', 0.1), ('rbf', 1.0), ('rbf', 10.0),]
    
    results = []
    best = None
    best_model = None
    for kernel, C in configs:
        # Fit the scaler on TRAIN ONLY. Do not fit or tune on validation data.
        svm = make_pipeline(StandardScaler(), SVC(kernel=kernel, C=C, gamma='scale', cache_size=1000))
        svm.fit(X_train, y_train)
        tr_pred = svm.predict(X_train)
        va_pred = svm.predict(X_val)
        row = {
            'kernel': kernel, 'C': C,
            'train_accuracy': accuracy_score(y_train, tr_pred),
            'val_accuracy': accuracy_score(y_val, va_pred),
            'val_macro_f1': f1_score(y_val, va_pred, average='macro', zero_division=0),}
        results.append(row)
        print(f'{kernel:6s} C={C:>4g}: train {row["train_accuracy"]:.2%} | '
              f'val {row["val_accuracy"]:.2%} | macro F1 {row["val_macro_f1"]:.4f}')
        if best is None or (row['val_accuracy'], row['val_macro_f1']) > (best['val_accuracy'], best['val_macro_f1']):
            best, best_model = row, svm

    with (out / 'svm_tuning.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (out / 'validation_predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subject_true', 'subject_predicted', 'condition', 'gei'])
        for rec, pred in zip(splits['val'], best_model.predict(X_val)):
            writer.writerow([rec['subject'], pred, rec['condition'], rec['gei']])
    joblib.dump({'pipeline': best_model, 'checkpoint': str(checkpoint),
                 'classes': classes, 'best': best}, out / 'best_resnet_svm.joblib')
    print(f'Best: {best["kernel"]} C={best["C"]}: val {best["val_accuracy"]:.2%} '
          f'| macro F1 {best["val_macro_f1"]:.4f}')
    print(f'Results: {out}')
    print('TEST SET NOT LOADED OR EVALUATED.')


if __name__ == '__main__':
    main()
