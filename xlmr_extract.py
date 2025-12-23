import argparse
import json
from pathlib import Path
import re
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import csv

def find_all_spans(sentence: str, target: str, case_insensitive: bool = True):
    """
    Return a list of (start, end) character spans for ALL occurrences of target in sentence.
    By default, matches are case-insensitive (safe for Latin; neutral for Hangul).
    """
    if not target:
        return []
    flags = re.IGNORECASE if case_insensitive else 0
    pattern = re.escape(target)
    return [(m.start(), m.end()) for m in re.finditer(pattern, sentence, flags)]

@torch.no_grad()
def encode_sentence(model, tokenizer, sentence: str, device: str, max_len: int):
    """
    Encode a sentence once, returning (hidden_states, offsets, encoding_dict).
    Uses fast tokenizer offset mapping.
    """
    enc = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=max_len,
        return_offsets_mapping=True,
    )
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    out = model(**enc)
    hidden = out.last_hidden_state[0]  # (seq, dim)
    return hidden, offsets

def span_to_token_positions(offsets, span):
    """
    Given tokenizer offsets and a character span (start,end),
    return token indices whose offsets overlap the span.
    """
    s0, s1 = span
    hit = []
    for j, (a, b) in enumerate(offsets):
        # Special tokens often have (0,0) in fast tokenizers; skip them.
        if a == b == 0:
            continue
        # Overlap test: token [a,b) overlaps span [s0,s1)
        if b > s0 and a < s1:
            hit.append(j)
    return hit

@torch.no_grad()
def extract_vectors_for_target(hidden, offsets, sentence: str, target: str):
    """
    Return a list of L2-normalized vectors, one per occurrence of target in sentence.
    This works even when target is embedded inside compounds (e.g., 헬스클럽).
    """
    spans = find_all_spans(sentence, target, case_insensitive=True)
    vecs = []
    for span in spans:
        hit_positions = span_to_token_positions(offsets, span)
        if not hit_positions:
            continue
        v = hidden[hit_positions].mean(dim=0).detach().cpu().numpy()
        v = v / (np.linalg.norm(v) + 1e-12)
        vecs.append((span, v))
    return vecs

def crop_around_span(sentence: str, span, max_chars: int):
    """
    Crop sentence around span to keep contexts compact and ensure the target appears.
    """
    if max_chars <= 0:
        return sentence.replace("\t", " ")
    s0, s1 = span
    half = max_chars // 2
    left = max(0, s0 - half)
    right = min(len(sentence), s1 + half)
    cropped = sentence[left:right]
    # Add ellipses if cropped
    if left > 0:
        cropped = "…" + cropped
    if right < len(sentence):
        cropped = cropped + "…"
    return cropped.replace("\t", " ")

def main():
    contexts = []  # list of dicts
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="sentence-per-line txt")
    ap.add_argument("--targets", required=True, help="json list or txt (one target per line)")
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--max_sent", type=int, default=5000000)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--min_occ", type=int, default=20, help="save only if occurrences >= this")
    ap.add_argument("--save_contexts", action="store_true",
                    help="also save matched sentences to contexts.tsv")
    ap.add_argument("--max_ctx_chars", type=int, default=240,
                    help="max chars for each saved context (cropped around match)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # load targets
    tgt_path = Path(args.targets)
    if tgt_path.suffix.lower() == ".json":
        targets = json.loads(tgt_path.read_text(encoding="utf-8"))
    else:
        targets = [l.strip() for l in tgt_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModel.from_pretrained(args.model).to(args.device)
    model.eval()

    vecs = {t: [] for t in targets}

    with open(args.corpus, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= args.max_sent:
                break
            sent = line.strip()
            if not sent:
                continue

            # Quick prefilter (cheap): only consider targets whose substring occurs
            low = sent.lower()
            candidate_targets = [t for t in targets if t.lower() in low]
            if not candidate_targets:
                continue

            # Encode sentence ONCE, then extract all targets/spans from same hidden states
            hidden, offsets = encode_sentence(model, tokenizer, sent, args.device, args.max_len)

            for t in candidate_targets:
                hits = extract_vectors_for_target(hidden, offsets, sent, t)
                if not hits:
                    continue
                for (span, v) in hits:
                    vecs[t].append(v)
                    if args.save_contexts:
                        contexts.append({
                            "target": t,
                            "span_start": span[0],
                            "span_end": span[1],
                            "sentence": crop_around_span(sent, span, args.max_ctx_chars),
                        })

    # save
    summary = []
    for t in targets:
        n = len(vecs[t])
        summary.append((t, n))
        if n >= args.min_occ:
            arr = np.stack(vecs[t], axis=0)
            np.save(out_dir / f"{t}.npy", arr)

    # write summary
    with open(out_dir / "summary.tsv", "w", encoding="utf-8") as sf:
        sf.write("target\toccurrences\tsaved\n")
        for t, n in summary:
            sf.write(f"{t}\t{n}\t{1 if n >= args.min_occ else 0}\n")

    if args.save_contexts:
        with open(out_dir / "contexts.tsv", "w", encoding="utf-8", newline="") as cf:
            w = csv.DictWriter(cf, fieldnames=["target", "span_start", "span_end", "sentence"], delimiter="\t")
            w.writeheader()
            w.writerows(contexts)

    print(f"Done. Wrote {out_dir/'summary.tsv'}")
    print("Top targets by occurrences:")
    for t, n in sorted(summary, key=lambda x: -x[1])[:15]:
        print(f"{t}\t{n}")

if __name__ == "__main__":
    main()
