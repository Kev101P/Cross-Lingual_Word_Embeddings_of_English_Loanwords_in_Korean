import argparse
import bz2
import re
from pathlib import Path

import mwxml
import mwparserfromhell


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def strip_wiki_markup(wikitext: str) -> str:
    # Parse MediaWiki markup -> plain text (keeps punctuation)
    code = mwparserfromhell.parse(wikitext)
    text = code.strip_code(normalize=True, collapse=True)
    return text


def split_en(text: str):
    text = normalize_ws(text)
    # fairly standard sentence split
    return re.split(r"(?<=[.!?])\s+", text)


def split_ko(text: str):
    text = normalize_ws(text)
    # baseline Korean split
    return re.split(r"(?<=[.!?])\s+|(?<=다\.)\s+|(?<=요\.)\s+", text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="Path to *wiki*-latest-pages-articles.xml.bz2")
    ap.add_argument("--lang", required=True, choices=["en", "ko"])
    ap.add_argument("--out", required=True, help="Output file (line-per-sentence)")
    ap.add_argument("--max_sents", type=int, default=100000)
    ap.add_argument("--progress_every", type=int, default=10000)

    # filters
    ap.add_argument("--min_chars", type=int, default=20)
    ap.add_argument("--max_chars", type=int, default=300)
    ap.add_argument("--lower_en", action="store_true")

    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    splitter = split_en if args.lang == "en" else split_ko

    n_sents = 0
    n_pages = 0

    # Stream bz2 -> mwxml
    with bz2.open(args.dump, "rb") as f_in, out_path.open("w", encoding="utf-8", newline="\n") as fo:
        dump = mwxml.Dump.from_file(f_in)

        for page in dump.pages:
            n_pages += 1

            # take latest revision text (most pages have at least one revision)
            # mwxml yields revisions in chronological order
            last_text = None
            for rev in page:
                last_text = rev.text

            if not last_text:
                continue

            # strip markup
            plain = strip_wiki_markup(last_text)
            if args.lang == "en" and args.lower_en:
                plain = plain.lower()

            # split into sentences
            for s in splitter(plain):
                s = normalize_ws(s)
                if not s:
                    continue
                if len(s) < args.min_chars or len(s) > args.max_chars:
                    continue

                fo.write(s + "\n")
                n_sents += 1

                if n_sents % args.progress_every == 0:
                    fo.flush()
                    print(f"[progress] sentences={n_sents:,} pages_seen={n_pages:,}")

                if n_sents >= args.max_sents:
                    fo.flush()
                    print(f"[done] wrote {n_sents:,} sentences; pages_seen={n_pages:,}")
                    return

    print(f"[end] dump exhausted. wrote {n_sents:,} sentences; pages_seen={n_pages:,}")


if __name__ == "__main__":
    main()
