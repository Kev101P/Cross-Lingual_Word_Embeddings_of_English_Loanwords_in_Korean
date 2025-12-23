import argparse
import re
from pathlib import Path
from word2word import Word2word


def load_vocab_from_vec(vec_path, max_vocab=None):
    vocab = []
    with open(vec_path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().split()
        if len(header) == 2 and header[0].isdigit():
            pass
        else:
            f.seek(0)

        for i, line in enumerate(f):
            if max_vocab and i >= max_vocab:
                break
            parts = line.rstrip().split()
            if not parts:
                continue
            vocab.append(parts[0])
    return vocab


def is_clean_token(s: str):
    if not s:
        return False
    if " " in s:
        return False
    if re.search(r"[0-9]", s):
        return False
    if re.search(r"[^\w가-힣\-]", s):
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", choices=["en2ko", "ko2en"], required=True)
    ap.add_argument("--src_vec", required=True, help="source language .vec file")
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--max_pairs", type=int, default=20000)
    ap.add_argument("--max_vocab", type=int, default=50000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.direction == "en2ko":
        src, tgt = "en", "ko"
    else:
        src, tgt = "ko", "en"

    w = Word2word(src, tgt)

    vocab = load_vocab_from_vec(args.src_vec, max_vocab=args.max_vocab)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    n = 0

    with out_path.open("w", encoding="utf-8", newline="\n") as fo:
        for word in vocab:
            if not is_clean_token(word):
                continue

            try:
                cands = w(word)
            except KeyError:
                continue

            for t in cands[:args.topk]:
                if not is_clean_token(t):
                    continue

                if src == "en":
                    pair = (t, word)   # ko<TAB>en
                else:
                    pair = (word, t)

                if pair in seen:
                    continue
                seen.add(pair)

                fo.write(pair[0] + "\t" + pair[1] + "\n")
                n += 1

                if n >= args.max_pairs:
                    print(f"[done] wrote {n} pairs")
                    return

    print(f"[end] wrote {n} pairs")


if __name__ == "__main__":
    main()
