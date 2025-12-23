import argparse
import os
import numpy as np


def l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (n + eps)


def sample_rows(X: np.ndarray, max_rows: int, seed: int = 0) -> np.ndarray:
    """Sample up to max_rows from X without replacement (for fitting SVD)."""
    n = X.shape[0]
    if max_rows <= 0 or n <= max_rows:
        return X
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_rows, replace=False)
    return X[idx]


def fit_mean_and_pcs(X_fit: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit mean vector and top-k PCs using SVD on mean-centered data.
    Returns (mean, Vk) where Vk has shape (k_eff, d).
    """
    X = X_fit.astype(np.float32, copy=False)
    mean = X.mean(axis=0, keepdims=True)
    Xc = X - mean

    n, d = Xc.shape
    k_eff = int(min(max(k, 0), n, d))
    if k_eff <= 0:
        return mean, np.zeros((0, d), dtype=np.float32)

    # SVD: Xc = U S Vt; PCs are rows of Vt
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Vk = Vt[:k_eff].astype(np.float32, copy=False)
    return mean, Vk


def apply_deanisotropy(X: np.ndarray, mean: np.ndarray, Vk: np.ndarray) -> np.ndarray:
    """
    Apply: center -> remove top PCs -> L2 norm
    """
    Y = X.astype(np.float32, copy=False)
    Y = Y - mean

    if Vk.shape[0] > 0:
        # project onto top PCs and subtract: Y - (Y Vk^T) Vk
        Y = Y - (Y @ Vk.T) @ Vk

    Y = l2_normalize(Y)
    return Y


def approx_offdiag_cos_mean(X: np.ndarray, pairs: int = 20000, seed: int = 0) -> float:
    """
    Approximate average cosine similarity among random pairs of rows (off-diagonal).
    """
    Xn = l2_normalize(X.astype(np.float32, copy=False))
    n = Xn.shape[0]
    if n < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=pairs)
    j = rng.integers(0, n, size=pairs)
    mask = (i != j)
    i, j = i[mask], j[mask]
    if len(i) == 0:
        return float("nan")
    cos = np.sum(Xn[i] * Xn[j], axis=1)
    return float(cos.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="One or more input .npy files (each N×D).")
    ap.add_argument("--k", type=int, default=5, help="Number of top PCs to remove. Try 3/5/10.")
    ap.add_argument("--fit_mode", choices=["combined", "perfile"], default="combined",
                    help="How to fit mean+PCs: combined (recommended for cross-lingual) or perfile.")
    ap.add_argument("--max_fit_rows", type=int, default=200000,
                    help="Max rows used to fit SVD (sample if larger). 0 means use all.")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for sampling / diagnostics.")
    ap.add_argument("--out_dir", default="", help="Output directory. If empty, use input file directory.")
    ap.add_argument("--suffix", default="", help="Extra suffix in output filename (optional).")
    ap.add_argument("--diagnostics", action="store_true", help="Print quick diagnostics before/after.")
    args = ap.parse_args()

    # Load all
    arrays = []
    for p in args.inputs:
        X = np.load(p)
        if X.ndim != 2:
            raise ValueError(f"{p}: expected 2D array, got shape {X.shape}")
        arrays.append(X)

    d = arrays[0].shape[1]
    for p, X in zip(args.inputs, arrays):
        if X.shape[1] != d:
            raise ValueError(f"Dim mismatch: {p} has d={X.shape[1]} but expected d={d}")

    if args.diagnostics:
        print("=== Diagnostics (before) ===")
        for p, X in zip(args.inputs, arrays):
            mean_cos = approx_offdiag_cos_mean(X, seed=args.seed)
            norms = np.linalg.norm(X.astype(np.float32, copy=False), axis=1)
            print(f"{os.path.basename(p)}: shape={X.shape}, dtype={X.dtype}, "
                  f"norm_mean={float(norms.mean()):.4f}, offdiag_cos~={mean_cos:.4f}")
        print()

    if args.fit_mode == "combined":
        X_fit = np.vstack([sample_rows(X, args.max_fit_rows, seed=args.seed) for X in arrays])
        mean, Vk = fit_mean_and_pcs(X_fit, k=args.k)
        fitted = [(mean, Vk) for _ in arrays]
    else:
        fitted = []
        for X in arrays:
            X_fit = sample_rows(X, args.max_fit_rows, seed=args.seed)
            mean, Vk = fit_mean_and_pcs(X_fit, k=args.k)
            fitted.append((mean, Vk))

    # Apply + save
    for p, X, (mean, Vk) in zip(args.inputs, arrays, fitted):
        Y = apply_deanisotropy(X, mean, Vk)

        base = os.path.basename(p)
        stem, ext = os.path.splitext(base)
        suf = args.suffix
        if suf and not suf.startswith("_"):
            suf = "_" + suf

        out_name = f"{stem}_deaniso_k{args.k}{suf}{ext}"
        out_dir = args.out_dir if args.out_dir else os.path.dirname(p)
        out_path = os.path.join(out_dir, out_name)

        os.makedirs(out_dir, exist_ok=True)
        np.save(out_path, Y)

        if args.diagnostics:
            mean_cos_after = approx_offdiag_cos_mean(Y, seed=args.seed + 1)
            print(f"[saved] {out_path}")
            print(f"        after offdiag_cos~={mean_cos_after:.4f}")

    if args.diagnostics:
        print("\nDone.")


if __name__ == "__main__":
    main()
