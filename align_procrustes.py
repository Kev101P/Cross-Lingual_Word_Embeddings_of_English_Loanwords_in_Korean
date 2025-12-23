import argparse
import numpy as np
from pathlib import Path


def load_word2vec_text(path: Path, max_vocab: int | None = None):
    """
    Loads word2vec text format: first line 'N D', then 'word v1 v2 ...'
    Returns:
      words: list[str]
      vecs:  np.ndarray shape (N, D) float32
      w2i:   dict[str,int]
    """
    words = []
    vecs = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split()
        if len(header) == 2 and header[0].isdigit():
            pass  # normal header
        else:
            # some files may not have header; treat header as data
            f.seek(0)

        for i, line in enumerate(f):
            if max_vocab is not None and i >= max_vocab:
                break
            parts = line.rstrip().split()
            if len(parts) < 3:
                continue
            w = parts[0]
            v = np.array(list(map(float, parts[1:])), dtype=np.float32)
            words.append(w)
            vecs.append(v)

    vecs = np.vstack(vecs).astype(np.float32)
    w2i = {w: i for i, w in enumerate(words)}
    return words, vecs, w2i


def l2_normalize(mat: np.ndarray, eps: float = 1e-12):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, eps)


def read_seed_tsv(seed_path: Path):
    pairs = []
    with seed_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            ko, en = parts
            pairs.append((ko.strip(), en.strip()))
    return pairs


def build_identity_seed(ko_words, en_words, min_len=3, max_pairs=5000):
    """
    Auto seed = identical tokens in both vocabs (case-sensitive).
    Useful for latin tokens/loanwords like 'sign', 'drive', numbers, acronyms.
    """
    en_set = set(en_words)
    pairs = []
    for w in ko_words:
        if len(pairs) >= max_pairs:
            break
        if len(w) < min_len:
            continue
        if w in en_set:
            pairs.append((w, w))
    return pairs


def orthogonal_procrustes(X: np.ndarray, Y: np.ndarray):
    """
    Solve W = argmin ||XW - Y||_F s.t. W^T W = I
    """
    M = X.T @ Y
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    W = U @ Vt
    return W.astype(np.float32)


def export_aligned_vec(out_path: Path, words, vecs):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n, d = vecs.shape
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"{n} {d}\n")
        for w, v in zip(words, vecs):
            f.write(w + " " + " ".join(map(lambda x: f"{x:.6f}", v.tolist())) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en_vec", required=True, help="EN word2vec text vectors (.vec)")
    ap.add_argument("--ko_vec", required=True, help="KO word2vec text vectors (.vec)")
    ap.add_argument("--out_dir", required=True, help="Output dir")

    ap.add_argument("--max_vocab", type=int, default=200000, help="Load top-N vocab for speed")
    ap.add_argument("--seed_tsv", default="", help="TSV: ko<TAB>en (optional)")
    ap.add_argument("--auto_seed", action="store_true", help="Use identical-token seed if no seed_tsv")
    ap.add_argument("--auto_seed_max", type=int, default=5000)

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    en_words, en_vecs, en2i = load_word2vec_text(Path(args.en_vec), max_vocab=args.max_vocab)
    ko_words, ko_vecs, ko2i = load_word2vec_text(Path(args.ko_vec), max_vocab=args.max_vocab)

    # Normalize (recommended for alignment)
    en_vecs = l2_normalize(en_vecs)
    ko_vecs = l2_normalize(ko_vecs)

    # Seed pairs
    seed_pairs = []
    if args.seed_tsv:
        seed_pairs = read_seed_tsv(Path(args.seed_tsv))
    elif args.auto_seed:
        seed_pairs = build_identity_seed(ko_words, en_words, max_pairs=args.auto_seed_max)

    if not seed_pairs:
        raise SystemExit(
            "No seed pairs found. Provide --seed_tsv aligned/seed.tsv OR use --auto_seed "
            "(works only if many identical tokens exist in both vocabs)."
        )

    # Build X (KO) and Y (EN)
    ko_idx = []
    en_idx = []
    for ko_w, en_w in seed_pairs:
        if ko_w in ko2i and en_w in en2i:
            ko_idx.append(ko2i[ko_w])
            en_idx.append(en2i[en_w])

    if len(ko_idx) < 200:
        raise SystemExit(f"Too few usable seed pairs after vocab filtering: {len(ko_idx)}. "
                         f"Try lowering --min_count in training or provide a bigger seed lexicon.")

    X = ko_vecs[np.array(ko_idx)]
    Y = en_vecs[np.array(en_idx)]

    W = orthogonal_procrustes(X, Y)
    np.save(out_dir / "W_ko2en.npy", W)

    # Map KO -> EN space
    ko_aligned = ko_vecs @ W
    ko_aligned = l2_normalize(ko_aligned)

    export_aligned_vec(out_dir / "ko_aligned.vec", ko_words, ko_aligned)

    print(f"[done] seed pairs used: {len(ko_idx)}")
    print(f"[done] saved: {out_dir / 'W_ko2en.npy'}")
    print(f"[done] saved: {out_dir / 'ko_aligned.vec'}")


if __name__ == "__main__":
    main()
