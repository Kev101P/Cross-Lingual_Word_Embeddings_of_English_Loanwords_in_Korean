import argparse
from pathlib import Path
from gensim.models import Word2Vec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to .w2v.model")
    ap.add_argument("--out_vec", required=True, help="Output .vec (text) path")
    ap.add_argument("--topn", type=int, default=200000, help="Export top-N most frequent words")
    ap.add_argument("--binary", action="store_true", help="Export in binary word2vec format")
    args = ap.parse_args()

    model_path = Path(args.model)
    out_path = Path(args.out_vec)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    m = Word2Vec.load(str(model_path))

    # gensim keeps vocab in descending frequency order; index_to_key is that order
    words = m.wv.index_to_key[: args.topn]
    vecs = m.wv[words]

    n = len(words)
    d = vecs.shape[1]

    if args.binary:
        # binary word2vec format
        m.wv.save_word2vec_format(str(out_path), binary=True, fvocab=None, total_vec=n)
        print(f"[done] wrote binary vectors to {out_path} (gensim handles topn poorly in binary mode)")
        return

    # text .vec
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"{n} {d}\n")
        for w, v in zip(words, vecs):
            f.write(w + " " + " ".join(f"{x:.6f}" for x in v.tolist()) + "\n")

    print(f"[done] wrote {n:,} vectors to {out_path}")

if __name__ == "__main__":
    main()
