#!/usr/bin/env python3
"""
Fine-tune ImageNet-pretrained ResNet-18 for closed-set CCGR-MINI GEI ID recognition.
Uses the SAME recording-level split file as train_cnn.py
First pretrained run downloads the official Torchvision ResNet-18 weights.

Reference for transfer learning and model training:
https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html

AI tools were used to assist with implementing helper functions, debugging, and code organization. 
The implementations were reviewed and tested. 
"""

from __future__ import annotations
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import accuracy_score, f1_score

# Use same normalization as the ImageNet weights (after repeating grayscale to RGB).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_splits(path: Path) -> dict[str, list[dict[str, str]]]:
    if not path.is_file(): raise FileNotFoundError(f"Split file not found: {path}\nRun the SVM split generator first.")
   
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    splits = {name: [r for r in rows if r['split'] == name]
              for name in ('train', 'val', 'test')}
    
    if any(not part for part in splits.values()): raise ValueError('Expected nonempty train, val and test partitions')
    paths = [r['gei'] for r in rows]
    
    if len(set(paths)) != len(paths): raise ValueError('Duplicate GEI in the split CSV')
    ids = {r['subject'] for r in splits['train']}
    for name in ('val', 'test'):
        if {r['subject'] for r in splits[name]} != ids:
            raise ValueError(f'{name} identities differ from training identities')
    return splits


def load_geis(root: Path, records: list[dict[str, str]], class_index: dict[str, int]):
    images, targets = [], []
    for row in records:
        path = root / row['gei']
        image = np.load(path, allow_pickle=False).astype(np.float32)
        if image.shape != (64, 64): raise ValueError(f'Expected a 64x64 GEI, got {image.shape} in {path}')
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1.001: raise ValueError(f'GEI must have finite pixel values in [0,1]: {path}')
        images.append(image[None, :, :])
        targets.append(class_index[row['subject']])
    return TensorDataset(torch.from_numpy(np.stack(images)), torch.tensor(targets, dtype=torch.long))


def prepare_batch(images: torch.Tensor, size: int):
    if images.shape[-1] != size:
        images = F.interpolate(images, size=(size, size), mode='bilinear', align_corners=False)
    images = images.repeat(1, 3, 1, 1)
    mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (images - mean) / std


def build_model(n_classes: int, pretrained: bool) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    try:
        net = resnet18(weights=weights)
    except Exception as exc:
        raise RuntimeError('Could not load pretrained weights. The first run requires an '
                           'internet connection to download Torchvision ResNet-18 weights.') from exc
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    return net


def set_training_stage(model: nn.Module, stage: str):

    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True
    if stage == 'fine_tune':
        for param in model.layer4.parameters():
            param.requires_grad = True
    model.eval()
    model.fc.train()
    if stage == 'fine_tune':
        model.layer4.train()


def build_optimizer(model: nn.Module, stage: str, head_lr: float, backbone_lr: float):
    groups = [{'params': list(model.fc.parameters()), 'lr': head_lr}]
    if stage == 'fine_tune':
        groups.append({'params': list(model.layer4.parameters()), 'lr': backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def assess(model, loader, device, image_size):
    model.eval()
    all_true, all_pred = [], []
    loss_sum = 0.0
    loss_fn = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for images, labels in loader:
            images = prepare_batch(images.to(device), image_size)
            labels = labels.to(device)
            logits = model(images)
            loss_sum += loss_fn(logits, labels).item() * len(labels)
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(logits.argmax(dim=1).cpu().tolist())
    return {
        'loss': loss_sum / len(all_true),
        'accuracy': accuracy_score(all_true, all_pred),
        'macro_f1': f1_score(all_true, all_pred, average='macro', zero_division=0),
        'predictions': all_pred,
    }


def main():
    ap = argparse.ArgumentParser(description='Fine-tune ResNet-18 on GEIs (100 known identities)')
    ap.add_argument('gei_root', type=Path)
    ap.add_argument('--split-file', type=Path, default=None)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--warmup-epochs', type=int, default=3,
                    help='Train the new classification head alone for this many initial epochs')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--image-size', type=int, default=128,
                    help='Resize GEIs to this size for the pretrained model (default 128)')
    ap.add_argument('--head-lr', type=float, default=5e-4)
    ap.add_argument('--backbone-lr', type=float, default=1e-4)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--scratch', action='store_true',
                    help='No ImageNet weights; useful only as a control or an offline code smoke test')
    args = ap.parse_args()
    if args.epochs < 1 or not (0 <= args.warmup_epochs <= args.epochs):
        ap.error('Require epochs >= 1 and 0 <= warmup-epochs <= epochs')
    if args.batch_size < 2 or args.image_size < 32 or args.patience < 1:
        ap.error('Require batch-size >= 2, image-size >= 32, patience >= 1')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = args.gei_root.expanduser().resolve()
    split_file = args.split_file.expanduser().resolve() if args.split_file else root / 'svm_rbf' / 'splits.csv'
    splits = read_splits(split_file)
    classes = sorted({r['subject'] for r in splits['train']}, key=int)
    index = {subject: i for i, subject in enumerate(classes)}

    train_data = load_geis(root, splits['train'], index)
    val_data = load_geis(root, splits['val'], index)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    train_eval_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = build_model(n_classes=len(classes), pretrained=not args.scratch).to(device)
    out = root / 'resnet18_gei'
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / 'best_resnet18.pt'
    total = sum(p.numel() for p in model.parameters())
    print(f'Device: {device} | ResNet-18 parameters: {total:,}')
    print(f'Pretrained ImageNet weights: {not args.scratch} | Input resize: {args.image_size}')
    print(f'Identities: {len(classes)} | train {len(train_data)} | val {len(val_data)} '
          f'| test {len(splits["test"])} (NOT LOADED)')
    print(f'Using recorded split file: {split_file}')

    history = []
    best_acc, best_f1, best_epoch = -1.0, -1.0, 0
    optimizer = None
    stage = None
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(1, args.epochs + 1):
        next_stage = 'head' if epoch <= args.warmup_epochs else 'fine_tune'
        if next_stage != stage:
            stage = next_stage
            set_training_stage(model, stage)
            optimizer = build_optimizer(model, stage, args.head_lr, args.backbone_lr)
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f'--- {stage.upper()} phase | trainable parameters: {n_trainable:,} ---')

        set_training_stage(model, stage)         # Ensure frozen backbone BatchNorm stays in eval mode each epoch.
        running_loss, count = 0.0, 0
        for images, labels in train_loader:
            images = prepare_batch(images.to(device), args.image_size)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)
            count += len(labels)

        train = assess(model, train_eval_loader, device, args.image_size)
        val = assess(model, val_loader, device, args.image_size)
        history.append({
            'epoch': epoch, 'stage': stage,
            'train_loss': train['loss'], 'train_accuracy': train['accuracy'],
            'train_macro_f1': train['macro_f1'],
            'val_loss': val['loss'], 'val_accuracy': val['accuracy'],
            'val_macro_f1': val['macro_f1'],
        })
        print(f'Epoch {epoch:03d} [{stage:9s}] | train acc {train["accuracy"]:.2%} '
              f'| val acc {val["accuracy"]:.2%} | val F1 {val["macro_f1"]:.4f} '
              f'| train loss {running_loss / count:.3f} | val loss {val["loss"]:.3f}', flush=True)

        if val['accuracy'] > best_acc or (val['accuracy'] == best_acc and val['macro_f1'] > best_f1):
            best_acc, best_f1, best_epoch = val['accuracy'], val['macro_f1'], epoch
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': classes,
                'image_size': args.image_size,
                'epoch': epoch,
                'validation_accuracy': float(best_acc),
                'validation_macro_f1': float(best_f1),
                'pretrained': not args.scratch,
                'stage': stage,
            }, checkpoint)
        elif epoch > args.warmup_epochs and epoch - max(best_epoch, args.warmup_epochs) >= args.patience:
            print(f'Early stopping: no improvement for {args.patience} fine-tuning epochs.')
            break

    with (out / 'history.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    # Save one row per validation recording in the original CSV order.
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved['model_state_dict'])
    val = assess(model, val_loader, device, args.image_size)
    with (out / 'validation_predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subject_true', 'subject_predicted', 'condition', 'gei'])
        for row, pred in zip(splits['val'], val['predictions']):
            writer.writerow([row['subject'], classes[pred], row['condition'], row['gei']])

    print(f'Best epoch: {best_epoch} | validation accuracy {best_acc:.2%} | '
          f'macro F1 {best_f1:.4f}')
    print(f'Files saved under: {out}')
    print('TEST SET NOT LOADED OR EVALUATED.')


if __name__ == '__main__':
    main()
