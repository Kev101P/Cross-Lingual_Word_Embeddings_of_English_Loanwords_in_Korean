import re
import csv
import argparse
from collections import Counter, defaultdict

# ====== 參數 ======
ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "ko", "both"], default="both",
                help="which language to validate")
ap.add_argument("--min_count", type=int, default=20)
ap.add_argument("--en_corpus", default="opensub_en_2M.txt")
ap.add_argument("--ko_corpus", default="opensub_ko_2M.txt")
args = ap.parse_args()

MIN_COUNT = args.min_count

LOANWORD_FORMS = {
    "talent": {"en": ["talent"], "ko": ["탤런트", "탈렌트", "talent"]},
    "stan": {"en": ["stan"], "ko": ["stan"]},
    "haul": {"en": ["haul"], "ko": ["haul", "하울"]},
    "drive": {"en": ["drive"], "ko": ["drive", "드라이브"]},
    "sign": {"en": ["sign"], "ko": ["sign", "사인", "싸인"]},
    "tmi": {"en": ["tmi"], "ko": ["tmi", "TMI", "티엠아이"]},
    "diet": {"en": ["diet"], "ko": ["diet", "다이어트", "다욧"]},
    "tension": {"en": ["tension"], "ko": ["tension", "텐션"]},
    "health": {"en": ["health"], "ko": ["health", "헬스"]},
    "sports": {"en": ["sports"], "ko": ["sports", "스포츠"]},
}

# ====== 工具 ======
def detect_form(token):
    has_latin = bool(re.search(r"[A-Za-z]", token))
    has_hangul = bool(re.search(r"[가-힣]", token))
    if has_latin and has_hangul:
        return "hybrid"
    elif has_hangul:
        return "hangul"
    elif has_latin:
        return "latin"
    else:
        return "other"

def count_forms(corpus_path, forms):
    counter = Counter()
    form_types = defaultdict(Counter)

    latin_forms = [f for f in forms if re.search(r"[A-Za-z]", f)]
    hangul_forms = [f for f in forms if re.search(r"[가-힣]", f)]

    patterns = []
    if latin_forms:
        patterns.append(r"\b(" + "|".join(map(re.escape, latin_forms)) + r")\b")
    if hangul_forms:
        patterns.append("(" + "|".join(map(re.escape, hangul_forms)) + ")")

    pattern = re.compile("|".join(patterns), re.IGNORECASE)

    with open(corpus_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            for m in pattern.finditer(line):
                token = m.group(0)          # ← 關鍵：一定是字串
                token_low = token.lower()
                counter[token_low] += 1
                form_types[token_low][detect_form(token)] += 1

    return counter, form_types


# ====== 主流程 ======
rows = []

for word, langs in LOANWORD_FORMS.items():
    for lang, forms in langs.items():

        if args.lang != "both" and lang != args.lang:
            continue

        corpus = args.en_corpus if lang == "en" else args.ko_corpus
        counter, form_types = count_forms(corpus, forms)
        total = sum(counter.values())

        overall = Counter()
        for _, c in form_types.items():   # c 是 Counter
            overall.update(c)

        dominant_form = overall.most_common(1)[0][0] if overall else "N/A"

        rows.append({
            "word": word,
            "language": lang,
            "total_count": total,
            "dominant_form": dominant_form,
            "pass_threshold": total >= MIN_COUNT,
        })

# ====== 輸出 ======
out_name = f"loanword_validation_{args.lang}.tsv"

with open(out_name, "w", newline="", encoding="utf-8") as out:
    writer = csv.DictWriter(
        out,
        fieldnames=["word", "language", "total_count", "dominant_form", "pass_threshold"],
        delimiter="\t"
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {out_name}")
