import argparse
import re
from pathlib import Path

HANGUL_RE = re.compile(r"[가-힣]")
LATIN_RE = re.compile(r"[A-Za-z]")

def ok_ko(s: str) -> bool:
    return bool(s) and (" " not in s) and bool(HANGUL_RE.search(s)) and len(s) >= 2

def ok_en(s: str) -> bool:
    return bool(s) and (" " not in s) and bool(LATIN_RE.search(s)) and len(s) >= 2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_tsv", required=True)
    ap.add_argument("--out_tsv", required=True)
    args = ap.parse_args()

    inp = Path(args.in_tsv)
    outp = Path(args.out_tsv)
    outp.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    total = 0
    with inp.open("r", encoding="utf-8", errors="ignore") as fi, \
         outp.open("w", encoding="utf-8", newline="\n") as fo:
        for line in fi:
            total += 1
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            ko, en = parts[0].strip(), parts[1].strip()

            if ok_ko(ko) and ok_en(en):
                fo.write(f"{ko}\t{en}\n")
                kept += 1

    print(f"[done] kept {kept:,} / {total:,} lines -> {outp}")

if __name__ == "__main__":
    main()
