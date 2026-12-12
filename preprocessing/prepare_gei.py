#!/usr/bin/env python3

import argparse
import csv
import pickle
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("gait_gei"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--frames", type=int, default=64)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    out = args.output.expanduser().resolve()

    if not root.is_dir():
        parser.error(f"Dataset root not found: {root}")

    files = sorted(root.rglob("*-sil.pkl"))
    if args.limit is not None:
        files = files[:args.limit]

    print(f"Found {len(files)} files to process")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    errors = []
    conditions = Counter()

    for i, path in enumerate(files, 1):
        rel = path.relative_to(root)

        if len(rel.parts) < 4:
            errors.append((str(rel), "unexpected directory layout"))
            continue

        subject, condition, recording = rel.parts[:3]

        try:
            with path.open("rb") as f:
                frames = np.asarray(pickle.load(f))

            if frames.ndim != 3 or frames.shape[1:] != (64, 64):
                raise ValueError(f"Unexpected shape {frames.shape}")
            if len(frames) == 0:
                raise ValueError("Empty recording")

            n = min(args.frames, len(frames))
            indices = np.linspace(0, len(frames) - 1, n, dtype=int)
            gei = frames[indices].astype(np.float32).mean(axis=0) / 255.0

            target = out / subject / condition / f"{recording}.npy"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, gei.astype(np.float32))

            rows.append({
                "subject": subject,
                "condition": condition,
                "recording": recording,
                "source": str(rel),
                "gei": str(target.relative_to(out)),
                "n_frames": len(frames),
                "used_frames": n,
            })

            conditions[condition] += 1

        except Exception as e:
            errors.append((str(rel), str(e)))

        if i % 2000 == 0 or i == len(files):
            print(f"Processed {i}/{len(files)} | "
                  f"Valid: {len(rows)} | Errors: {len(errors)}")

    # Save results
    with (out / "gei_manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "subject", "condition", "recording", "source",
            "gei", "n_frames", "used_frames"
        ])
        writer.writeheader()
        writer.writerows(rows)

    with (out / "condition_counts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "recordings"])
        writer.writerows(sorted(conditions.items()))

    with (out / "errors.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "error"])
        writer.writerows(errors)

    print("\nDONE")
    print(f"Valid GEIs: {len(rows)}")
    print(f"Errors: {len(errors)}")
    print(f"Conditions: {len(conditions)}")
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
