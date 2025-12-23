import argparse
import json
import os
import numpy as np
from sklearn.cluster import KMeans


# ----------------------------
# IO helpers
# ----------------------------
def read_contexts_tsv(path: str):
    """
    Reads contexts file.
    Each line is either a sentence OR tab-separated; we take the last column.
    Skips empty lines.
    """
    sentences = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            sent = parts[-1].strip()
            sentences.append(sent)
    return sentences


def save_lines(path: str, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in lines:
            f.write(s.replace("\n", " ").strip() + "\n")


def robust_align(sentences, X):
    """
    If mismatch by a few rows, truncate the longer one.
    This protects you from 1 extra empty line / header line issues.
    """
    n_ctx = len(sentences)
    n_npy = X.shape[0]
    if n_ctx == n_npy:
        return sentences, X

    print(f"[Warn] mismatch: contexts={n_ctx}, npy={n_npy}")
    if n_ctx > n_npy:
        sentences = sentences[:n_npy]
        print(f"[Fix] truncated contexts -> {len(sentences)}")
    else:
        X = X[:n_ctx]
        print(f"[Fix] truncated npy -> {X.shape[0]}")

    if len(sentences) != X.shape[0]:
        raise ValueError(f"Still mismatched after fix: contexts={len(sentences)} vs npy={X.shape[0]}")
    return sentences, X


def deduplicate(sentences, X):
    """
    Remove duplicated sentences; keep first occurrence.
    """
    seen = set()
    new_sents = []
    new_vecs = []
    for s, v in zip(sentences, X):
        key = s.strip()
        if key in seen:
            continue
        seen.add(key)
        new_sents.append(s)
        new_vecs.append(v)
    return new_sents, np.stack(new_vecs)


# ----------------------------
# Vector helpers
# ----------------------------
def compute_cos_to_center(X, center):
    """
    Cosine similarity between each row of X and center.
    """
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    cn = center / (np.linalg.norm(center) + 1e-12)
    return (Xn @ cn).astype(np.float64)


# ----------------------------
# Reporting / saving summaries
# ----------------------------
def print_cluster_examples(cluster_id, idxs, sentences, X, centers, topk):
    center = centers[cluster_id]
    cos = compute_cos_to_center(X[idxs], center)
    order = np.argsort(-cos)[:topk]

    print(f"\n=== Cluster {cluster_id} (n={len(idxs)}) ===\n")
    for rank, j in enumerate(order, start=1):
        global_i = idxs[j]
        print(f"#{rank}  cos_to_center={cos[j]:.4f}")
        print(sentences[global_i])
        print()


def summarize_clusters(sentences, X, labels, out_prefix):
    """
    Save cluster centroids + representative sentence per cluster.
    Writes:
      - {out_prefix}_centroids.npy
      - {out_prefix}_summary.json
    """
    K = int(labels.max()) + 1
    D = X.shape[1]
    centroids = np.zeros((K, D), dtype=np.float32)
    summary = []

    for c in range(K):
        idxs = np.where(labels == c)[0]
        Xc = X[idxs]
        centroid = Xc.mean(axis=0)
        centroids[c] = centroid

        cos = compute_cos_to_center(Xc, centroid)
        best_local = int(np.argmax(cos))
        best_global = int(idxs[best_local])

        summary.append({
            "cluster": int(c),
            "size": int(len(idxs)),
            "rep_cos_to_centroid": float(cos[best_local]),
            "rep_sentence": sentences[best_global],
        })

    np.save(out_prefix + "_centroids.npy", centroids)
    with open(out_prefix + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Saved] centroids -> {out_prefix}_centroids.npy")
    print(f"[Saved] summary   -> {out_prefix}_summary.json")


# ----------------------------
# KMeans runner
# ----------------------------
def run_kmeans(X, k, seed, n_init):
    km = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_
    return labels, centers


# ----------------------------
# Interactive prompts
# ----------------------------
def ask_save_stage1():
    while True:
        raw = input("Save Stage 1 cluster summaries? (Y/N): ").strip().lower()
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print("Please input Y or N.")


def ask_focus_cluster(k: int):
    """
    Ask user to choose a focus cluster for Stage 2.
    Returns int cluster_id or None if user says no.
    """
    while True:
        raw = input(f"\nStage 1 finished. Focus which cluster for Stage 2? (0-{k-1} / n to stop): ").strip().lower()
        if raw in {"n", "no", "none", ""}:
            return None
        try:
            cid = int(raw)
            if 0 <= cid < k:
                return cid
            print(f"Please input an integer in [0, {k-1}], or 'n'.")
        except ValueError:
            print(f"Please input an integer in [0, {k-1}], or 'n'.")


def ask_focus_k():
    while True:
        raw = input("Stage 2: how many clusters (k)? (e.g., 2 or 3): ").strip()
        try:
            kk = int(raw)
            if kk >= 2:
                return kk
            print("Please input an integer >= 2.")
        except ValueError:
            print("Please input an integer >= 2.")


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True, help="Path to .npy embeddings (N x D).")
    ap.add_argument("--contexts", required=True, help="Path to contexts.tsv (N lines).")
    ap.add_argument("--target", required=True, help="Target word label for reporting.")
    ap.add_argument("--k", type=int, required=True, help="Number of clusters for Stage 1 KMeans.")
    ap.add_argument("--topk", type=int, default=15, help="Top examples per cluster.")
    ap.add_argument("--seed", type=int, default=0, help="Random seed.")
    ap.add_argument("--n_init", type=int, default=10, help="KMeans n_init.")
    ap.add_argument("--dedup", action="store_true", help="Deduplicate identical sentences before clustering.")
    ap.add_argument("--out_dir", default="cluster_outputs", help="Output directory.")

    # Optional: fully non-interactive Stage2 (for scripting/repro)
    ap.add_argument("--focus_cluster", type=int, default=None, help="Stage 2 focus cluster id (non-interactive).")
    ap.add_argument("--focus_k", type=int, default=None, help="Stage 2 k (non-interactive).")

    # Interactive mode
    ap.add_argument(
        "--interactive_stage2",
        action="store_true",
        help="After Stage 1, interactively ask: save stage1? focus cluster? stage2 k?"
    )

    args = ap.parse_args()

    # Load data
    X = np.load(args.npy).astype(np.float32)
    sentences = read_contexts_tsv(args.contexts)
    sentences, X = robust_align(sentences, X)

    if args.dedup:
        sentences, X = deduplicate(sentences, X)
        print(f"After deduplication: {len(sentences)} instances")

    os.makedirs(args.out_dir, exist_ok=True)

    # -----------------------
    # Stage 1
    # -----------------------
    print(f"\nKMeans clustering for target='{args.target}', Stage1 k={args.k}\n")
    labels1, centers1 = run_kmeans(X, args.k, args.seed, args.n_init)

    labels1_path = os.path.join(args.out_dir, f"{args.target}_stage1_k{args.k}_labels.npy")
    np.save(labels1_path, labels1)
    print(f"[Saved] stage1 labels -> {labels1_path}")

    for c in range(args.k):
        idxs = np.where(labels1 == c)[0].tolist()
        print_cluster_examples(c, idxs, sentences, X, centers1, args.topk)

    # Decide stage-2 parameters
    focus_cluster = args.focus_cluster
    focus_k = args.focus_k

    if args.interactive_stage2:
        # NEW: ask whether to save stage1 summaries
        if ask_save_stage1():
            out_prefix1 = os.path.join(args.out_dir, f"{args.target}_stage1_k{args.k}")
            summarize_clusters(sentences, X, labels1, out_prefix1)

        # then ask whether to focus any cluster for stage2
        focus_cluster = ask_focus_cluster(args.k)
        if focus_cluster is None:
            print("\n[Stage 2] skipped.")
            return
        focus_k = ask_focus_k()

    # Non-interactive: only run stage2 if both provided
    if focus_cluster is None or focus_k is None:
        return

    if focus_cluster < 0 or focus_cluster >= args.k:
        raise ValueError(f"--focus_cluster must be in [0, {args.k-1}]")

    # -----------------------
    # Stage 2
    # -----------------------
    focus_idxs = np.where(labels1 == focus_cluster)[0]
    X2 = X[focus_idxs]
    s2 = [sentences[i] for i in focus_idxs.tolist()]

    subset_npy = os.path.join(args.out_dir, f"{args.target}_stage1_k{args.k}_cluster{focus_cluster}.npy")
    subset_ctx = os.path.join(args.out_dir, f"{args.target}_stage1_k{args.k}_cluster{focus_cluster}.txt")
    np.save(subset_npy, X2)
    save_lines(subset_ctx, s2)
    print(f"\n[Saved] subset npy      -> {subset_npy}")
    print(f"[Saved] subset contexts -> {subset_ctx}")

    print(f"\n[Stage 2] KMeans on focus_cluster={focus_cluster} with k={focus_k}\n")
    labels2, centers2 = run_kmeans(X2, focus_k, args.seed, args.n_init)

    labels2_path = os.path.join(
        args.out_dir, f"{args.target}_stage2_from_k{args.k}_c{focus_cluster}_k{focus_k}_labels.npy"
    )
    np.save(labels2_path, labels2)
    print(f"[Saved] stage2 labels -> {labels2_path}")

    # Always save stage2 summary (centroids + reps) because it's what you need for cross-lingual comparison
    out_prefix2 = os.path.join(args.out_dir, f"{args.target}_stage2_from_k{args.k}_c{focus_cluster}_k{focus_k}")
    summarize_clusters(s2, X2, labels2, out_prefix2)

    # Print representative examples for stage2 clusters
    for c in range(focus_k):
        idxs_local = np.where(labels2 == c)[0].tolist()
        print(f"\n=== Stage2 Cluster {c} (n={len(idxs_local)}) ===\n")
        center = centers2[c]
        cos = compute_cos_to_center(X2[idxs_local], center)
        order = np.argsort(-cos)[:args.topk]
        for rank, j in enumerate(order, start=1):
            print(f"#{rank}  cos_to_center={cos[j]:.4f}")
            print(s2[idxs_local[j]])
            print()


if __name__ == "__main__":
    main()
