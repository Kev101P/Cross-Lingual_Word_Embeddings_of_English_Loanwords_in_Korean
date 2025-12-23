import argparse
import numpy as np
from pathlib import Path


def load_word2vec_text(path: Path, max_vocab: int | None = None):
    words = []
    vecs = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split()
        if not (len(header) == 2 and header[0].isdigit()):
            f.seek(0)

        for i, line in enumerate(f):
            if max_vocab is not None and i >= max_vocab:
                break
            parts = line.rstrip().split()
            if len(parts) < 3:
                continue
            w = parts[0]
            v = np.asarray(list(map(float, parts[1:])), dtype=np.float32)
            words.append(w)
            vecs.append(v)

    vecs = np.vstack(vecs).astype(np.float32)
    w2i = {w: i for i, w in enumerate(words)}
    return words, vecs, w2i


def l2_normalize(mat: np.ndarray, eps: float = 1e-12):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, eps)


def cosine(u: np.ndarray, v: np.ndarray):
    return float(np.dot(u, v))


def topk_neighbors(query_vec: np.ndarray, words: list[str], vecs: np.ndarray, k: int, exclude_word: str | None = None):
    # assumes vecs already normalized
    sims = vecs @ query_vec
    if exclude_word is not None:
        # if exact match exists, suppress it
        # caller may pass exclude_word not in vocab; ignore
        pass
    idx = np.argpartition(-sims, kth=min(k + 20, len(sims) - 1))[: min(k + 20, len(sims))]
    idx = idx[np.argsort(-sims[idx])]
    out = []
    for j in idx:
        w = words[int(j)]
        if exclude_word is not None and w == exclude_word:
            continue
        out.append((w, float(sims[int(j)])))
        if len(out) >= k:
            break
    return out


def get_vec(w: str, w2i: dict[str, int], vecs: np.ndarray):
    if w not in w2i:
        return None
    return vecs[w2i[w]]


def pretty_block(title: str, pairs):
    print("\n" + "=" * 80)
    print(title)
    print("-" * 80)
    for w, s in pairs:
        print(f"{w:30s}  {s: .4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en_vec", required=True, help="EN vectors in word2vec text format (.vec)")
    ap.add_argument("--ko_aligned_vec", required=True, help="KO aligned vectors (.vec) output from alignment")
    ap.add_argument("--k", type=int, default=30, help="top-k neighbors")
    ap.add_argument("--max_vocab_en", type=int, default=None)
    ap.add_argument("--max_vocab_ko", type=int, default=None)
    ap.add_argument("--mix", action="store_true", help="Also compute neighbors in the mixed (EN + KO-aligned) space")
    ap.add_argument("--queries", default="sign,사인,싸인,sign:ko", help=(
        "Comma-separated queries. "
        "Default: sign (EN), 사인 (KO), 싸인 (KO), sign:ko (KO token 'sign'). "
        "Use suffix ':en' or ':ko' to force language, e.g., 'sign:en,sign:ko'."
    ))
    args = ap.parse_args()

    en_words, en_vecs, en2i = load_word2vec_text(Path(args.en_vec), max_vocab=args.max_vocab_en)
    ko_words, ko_vecs, ko2i = load_word2vec_text(Path(args.ko_aligned_vec), max_vocab=args.max_vocab_ko)

    # normalize
    en_vecs = l2_normalize(en_vecs)
    ko_vecs = l2_normalize(ko_vecs)

    # parse queries
    raw_qs = [q.strip() for q in args.queries.split(",") if q.strip()]
    queries = []
    for q in raw_qs:
        if q.endswith(":en"):
            queries.append((q[:-3], "en"))
        elif q.endswith(":ko"):
            queries.append((q[:-3], "ko"))
        else:
            # default heuristic: Hangul -> KO, else EN
            if any("\uac00" <= ch <= "\ud7a3" for ch in q):
                queries.append((q, "ko"))
            else:
                queries.append((q, "en"))

    # cross-lingual cosine table based on queries
    en_q = [q for q, lang in queries if lang == "en"]
    ko_q = [q for q, lang in queries if lang == "ko"]

    if en_q and ko_q:
        rows = []
        for qe in en_q:
            ve = get_vec(qe, en2i, en_vecs)
            if ve is None:
                continue
            for qk in ko_q:
                vk = get_vec(qk, ko2i, ko_vecs)
                if vk is None:
                    sim = float("nan")
                else:
                    sim = cosine(ve, vk)
                rows.append((f"{qe} (EN)  vs  {qk} (KO-aligned)", sim))

        pretty_block("Cross-lingual cosine similarity (from --queries)", rows)


    # neighbors within each space
    for q, lang in queries:
        if lang == "en":
            v = get_vec(q, en2i, en_vecs)
            if v is None:
                print(f"\n[warn] query '{q}:en' not found in EN vocab")
                continue
            nb = topk_neighbors(v, en_words, en_vecs, args.k, exclude_word=q)
            pretty_block(f"EN neighbors for '{q}' (in EN space)", nb)
        else:
            v = get_vec(q, ko2i, ko_vecs)
            if v is None:
                print(f"\n[warn] query '{q}:ko' not found in KO vocab")
                continue
            nb = topk_neighbors(v, ko_words, ko_vecs, args.k, exclude_word=q)
            pretty_block(f"KO-aligned neighbors for '{q}' (in EN space, KO vocab only)", nb)

    # mixed neighbors (EN + KO-aligned together)
    if args.mix:
        mix_words = en_words + [f"ko:{w}" for w in ko_words]
        mix_vecs = np.vstack([en_vecs, ko_vecs]).astype(np.float32)
        mix_vecs = l2_normalize(mix_vecs)

        for q, lang in queries:
            if lang == "en":
                v = get_vec(q, en2i, en_vecs)
                if v is None:
                    continue
                nb = topk_neighbors(v, mix_words, mix_vecs, args.k, exclude_word=q)
                pretty_block(f"MIXED neighbors for '{q}:en' (EN + KO-aligned)", nb)
            else:
                v = get_vec(q, ko2i, ko_vecs)
                if v is None:
                    continue
                nb = topk_neighbors(v, mix_words, mix_vecs, args.k, exclude_word=f"ko:{q}")
                pretty_block(f"MIXED neighbors for '{q}:ko' (EN + KO-aligned)", nb)


if __name__ == "__main__":
    main()
