"""Cross-check the PDF corpus against an independent source (Jurisite Tunisie).

The official 2005 PDF is the corpus used by LexiRAG. This script downloads the
French HTML version of the COC published by Jurisite Tunisie, extracts the
current wording of each article (struck-through former wordings and amendment
pop-ups are removed) and compares it with the text extracted from the PDF.

Outputs results/source_verification.json with, for every article found in both
sources, a normalised similarity ratio. Low ratios point either to extraction
errors or to amendments made after 2005 (Jurisite is updated over time).

Usage: python scripts/verify_against_jurisite.py [--refresh]
"""
from __future__ import annotations

import argparse
import codecs
import difflib
import html
import json
import re
import statistics
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, get_settings  # noqa: E402

BASE = "https://www.jurisitetunisie.com/tunisie/codes/coc/"
CACHE = PROJECT_ROOT / "data/raw/jurisite/pages"
HEADERS = {"User-Agent": "Mozilla/5.0 (LexiRAG academic project)"}

# Pages mix UTF-8 and cp1252 bytes: decode as UTF-8 and fall back per byte.
codecs.register_error("cp1252_fallback", lambda e: (e.object[e.start:e.end].decode("cp1252", "replace"), e.end))

ART_HEAD = re.compile(r"^\s*Art(?:icle|\.)?\s*(Premier|premier|\d+)\s*(bis|ter)?\b[^-]{0,120}?-\s*", re.S)


def fetch(session: requests.Session, name: str, refresh: bool) -> str:
    path = CACHE / name
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    resp = session.get(BASE + name, timeout=60)
    resp.raise_for_status()
    text = resp.content.decode("utf-8", "cp1252_fallback")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    time.sleep(0.4)  # be polite
    return text


def crawl(refresh: bool) -> dict[str, str]:
    """Follow menu pages and 'Section Suivante' links; return {page: html}."""
    pages: dict[str, str] = {}
    with requests.Session() as s:
        s.headers.update(HEADERS)
        menus, queue = set(), ["menu.html"]
        content_queue: list[str] = []
        while queue:
            m = queue.pop()
            if m in menus:
                continue
            menus.add(m)
            page = fetch(s, m, refresh)
            for href in re.findall(r'href="([^"]+)"', page):
                href = href.split("/tunisie/codes/coc/")[-1]
                if re.fullmatch(r"menu[-\d]*\.html", href):
                    queue.append(href)
                elif re.fullmatch(r"Coc\d+\.htm", href):
                    content_queue.append(href)
        while content_queue:
            name = content_queue.pop()
            if name in pages:
                continue
            pages[name] = fetch(s, name, refresh)
            nxt = re.search(r'<a href="([^"]+)"><span[^>]*title="Section Suivante"', pages[name])
            if nxt and re.fullmatch(r"Coc\d+\.htm", nxt.group(1)):
                content_queue.append(nxt.group(1))
    return pages


def extract_articles(page_html: str) -> dict[str, str]:
    if '#BeginEditable "texte" -->' not in page_html:
        return {}
    body = page_html.split('#BeginEditable "texte" -->', 1)[1].split("<!-- #EndEditable", 1)[0]
    # Anchors can split article numbers: 'Art. 6<a name="681"></a>81.'
    body = re.sub(r'<a name="[^"]*">\s*</a>', "", body, flags=re.I)
    body = re.sub(r"<del>.*?</del>", " ", body, flags=re.S | re.I)
    body = re.sub(r'<span id="footnote.*?</span>', " ", body, flags=re.S | re.I)
    body = re.sub(r"<sup>.*?</sup>", " ", body, flags=re.S | re.I)
    out = {}
    for seg in body.split('<img src="/expandcollapse/menu_14.png"')[1:]:
        seg = re.sub(r"^[^>]*>", "", seg, count=1)  # rest of the <img> tag
        text = html.unescape(re.sub(r"<[^>]+>", " ", seg))
        m = ART_HEAD.match(text)
        if not m:
            continue
        num = "1" if m.group(1).lower() == "premier" else str(int(m.group(1)))
        aid = f"{num} {m.group(2).lower()}" if m.group(2) else num
        content = text[m.end():].strip().lstrip("*").strip()  # "**" marks amended articles
        out.setdefault(aid, content)
    return out


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("’", "'")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="re-télécharger les pages en cache")
    args = parser.parse_args()
    settings = get_settings()

    pdf_articles = {}
    with open(settings.articles_path, encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            if a["status"] == "en vigueur":
                pdf_articles[a["article_id"]] = a["text"]

    pages = crawl(args.refresh)
    web_articles: dict[str, str] = {}
    for name in sorted(pages):
        web_articles.update(extract_articles(pages[name]))

    rows = []
    for aid, pdf_text in pdf_articles.items():
        if aid not in web_articles:
            continue
        a, b = normalise(pdf_text), normalise(web_articles[aid])
        ratio = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
        rows.append({"article_id": aid, "similarity": round(ratio, 4)})
    ratios = [r["similarity"] for r in rows]
    differing = sorted((r for r in rows if r["similarity"] < 0.9), key=lambda r: r["similarity"])
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "jurisite_pages": len(pages),
        "jurisite_articles_extracted": len(web_articles),
        "pdf_articles_in_force": len(pdf_articles),
        "articles_compared": len(rows),
        "similarity_mean": round(statistics.mean(ratios), 4) if ratios else None,
        "similarity_median": round(statistics.median(ratios), 4) if ratios else None,
        "share_similarity_ge_0.95": round(sum(r >= 0.95 for r in ratios) / len(ratios), 4) if ratios else None,
        "articles_below_0.9": differing,
    }
    out = PROJECT_ROOT / "results/source_verification.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "articles_below_0.9"}
    summary["n_articles_below_0.9"] = len(differing)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Articles les plus différents :", [(r["article_id"], r["similarity"]) for r in differing[:15]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
