#!/usr/bin/env python3

import argparse
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('gei_root', type=Path, help='Directory containing gei_manifest.csv')
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()

    if args.count < 1:
        parser.error('--count must be positive')

    root = args.gei_root.expanduser().resolve()
    #root = args.gei_root.expanduser()
    manifest = root / 'gei_manifest.csv'
    
    with manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        parser.error('Manifest is empty')

    # Prefer distinct people first
    chosen = []
    seen_subjects = set()

    for row in rows:
        if row['subject'] not in seen_subjects:
            chosen.append(row)
            seen_subjects.add(row['subject'])
            if len(chosen) >= args.count:
                break
            
    if len(chosen) < args.count:
        seen_paths = {r['gei'] for r in chosen}
        for row in rows:
            if row['gei'] not in seen_paths:
                chosen.append(row)
                seen_paths.add(row['gei'])
                if len(chosen) >= args.count:
                    break
                
    cols = min(4, len(chosen))
    nrows = (len(chosen) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(3.1*cols, 3.5*nrows), squeeze=False)

    for ax in axes.flat:
        ax.axis('off')

    for ax, row in zip(axes.flat, chosen):
        arr = np.load(root / row['gei'], allow_pickle=False)
        if arr.shape != (64, 64):
            raise ValueError(f"Unexpected GEI shape {arr.shape} in {row['gei']}")
        ax.imshow(arr, cmap='gray', vmin=0, vmax=255 if arr.max() > 1 else 1)
        ax.set_title(f"ID {row['subject']} | {row['condition']}\n{row['used_frames']}/{row['n_frames']} frames", fontsize=10)
        ax.axis('off')

    fig.suptitle('CCGR-Mini: Gait Energy Images', fontsize=15)
    fig.tight_layout()

    output = args.output or root / 'gei_examples.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches='tight')

    plt.close(fig)
    
    print(f'Saved {len(chosen)} GEIs to: {output}')
    print(f'Distinct subjects shown: {len({r["subject"] for r in chosen})}')

if __name__ == '__main__':
    main()
