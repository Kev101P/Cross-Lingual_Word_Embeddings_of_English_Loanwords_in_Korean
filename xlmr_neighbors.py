import argparse
import csv
from pathlib import Path
import numpy as np

def l2norm(x):
    return x / (np.linalg.norm(x) + 1e-12)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True, help="e.g., xlmr_ko_drive/드라이브.npy")
    ap.add_argument("--contexts", required=True, help="contexts.tsv produced by --save_contexts")
    ap.add_argument("--target", required=True, help="the exact target string to filter, e.g., 드라이브")
    ap.add_argument("--topk", type=int, default=30)
    args = ap.parse_args()

    X = np.load(args.npy)  # (N, 768)
    X = np.asarray(X, dtype=np.float32)
    X = np.stack([l2norm(v) for v in X], axis=0)

    mu = l2norm(X.mean(axis=0))
    sims = X @ mu  # cosine to mean

    # load contexts in same order as embeddings were appended
    ctx = []
    with open(args.contexts, "r", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            if row["target"] == args.target:
                ctx.append(row["sentence"])

    if len(ctx) != X.shape[0]:
        print(f"[WARN] contexts count ({len(ctx)}) != vectors ({X.shape[0]}).")
        print("This usually means your targets file had multiple targets and you're mixing them.")
        print("Fix: run one target at a time OR write separate contexts per target.")
        return

    idxs = np.argsort(-sims)[: args.topk]

    print(f"Top {args.topk} representative contexts for target='{args.target}'")
    for rank, i in enumerate(idxs, 1):
        print(f"\n#{rank}  cos_to_mean={sims[i]:.4f}")
        print(ctx[i])

if __name__ == "__main__":
    main()
