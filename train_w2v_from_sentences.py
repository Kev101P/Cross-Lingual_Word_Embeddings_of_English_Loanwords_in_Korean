import argparse
import os
from collections import Counter
from pathlib import Path

from gensim.models import Word2Vec
from gensim.models.word2vec import LineSentence


def count_targets(corpus_path: Path, targets, max_lines=None):
    """
    Quick frequency check for target tokens under the same tokenization
    Word2Vec will see (whitespace-split).
    """
    counts = Counter()
    total = 0
    with corpus_path.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            toks = line.strip().split()
            total += 1
            for t in targets:
                counts[t] += toks.count(t)
    return total, counts


def train_word2vec(
    corpus_path: Path,
    out_dir: Path,
    vector_size: int = 300,
    window: int = 5,
    min_count: int = 20,
    negative: int = 10,
    sg: int = 1,
    sample: float = 1e-4,
    epochs: int = 5,
    workers: int | None = None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = workers or os.cpu_count() or 4

    sentences = LineSentence(str(corpus_path))

    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        negative=negative,
        sg=sg,              # 1=skip-gram, 0=CBOW
        sample=sample,
        epochs=epochs,
        workers=workers,
    )

    model_path = out_dir / (corpus_path.stem + f".w2v.model")
    model.save(str(model_path))

    # Also export vectors in word2vec text format for alignment tools later
    vec_path = out_dir / (corpus_path.stem + f".w2v.vec")
    model.wv.save_word2vec_format(str(vec_path), binary=False)

    return model_path, vec_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="Path to line-per-sentence .txt")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--lang", choices=["en", "ko"], required=True)

    # hyperparams
    ap.add_argument("--vector_size", type=int, default=300)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min_count", type=int, default=20)
    ap.add_argument("--negative", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=0)

    # optional checks
    ap.add_argument("--check_lines", type=int, default=200000, help="Lines to scan for target freq check (0=skip)")
    args = ap.parse_args()

    corpus_path = Path(args.corpus)
    out_dir = Path(args.out_dir)
    workers = args.workers if args.workers > 0 else None

    # Targets you care about (feel free to add more loanwords here)
    if args.lang == "en":
        targets = ["sign", "drive", "diet", "health", "sports"]
    else:
        targets = ["사인", "드라이브", "다이어트", "헬스", "스포츠"]

    if args.check_lines and args.check_lines > 0:
        n_lines, counts = count_targets(corpus_path, targets, max_lines=args.check_lines)
        print(f"[check] scanned {n_lines:,} lines (approx). target token counts:")
        for t in targets:
            print(f"  {t}: {counts[t]:,}")

        # Heuristic warning for min_count
        # (counts here are occurrences; min_count is document frequency-ish for Word2Vec vocab,
        # but low occurrence is still a good warning.)
        for t in targets:
            if counts[t] < args.min_count:
                print(f"[warn] '{t}' occurrences < min_count ({args.min_count}). "
                      f"It may be OOV in the final model. Consider lowering --min_count.")

    model_path, vec_path = train_word2vec(
        corpus_path=corpus_path,
        out_dir=out_dir,
        vector_size=args.vector_size,
        window=args.window,
        min_count=args.min_count,
        negative=args.negative,
        epochs=args.epochs,
        sg=1,
        sample=1e-4,
        workers=workers,
    )
    print(f"[done] model: {model_path}")
    print(f"[done] vectors: {vec_path}")


if __name__ == "__main__":
    main()
