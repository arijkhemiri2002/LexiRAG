"""Download the official French PDF of the Tunisian Code des obligations et des contrats.

Source: WIPO Lex record 8186 (TN034) – "Code des Obligations et des Contrats",
édition mise à jour et revue conformément à la loi n° 2005-87 du 15 août 2005,
publiée par le Ministère de la Justice et des Droits de l'Homme (République Tunisienne).

WIPO serves the file through a signed, expiring URL, so the record page is read
first to obtain a fresh link. The downloaded file is checked (PDF signature,
page count, title page) and its SHA-256 is compared with the reference hash.

Usage: python scripts/download_sources.py [--force]
"""
from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_settings  # noqa: E402
from src.ingestion.pdf_loader import file_sha256  # noqa: E402

RECORD_URL = "https://www.wipo.int/wipolex/fr/legislation/details/8186"
PDF_PATTERN = re.compile(r"https://wipolex-res\.wipo\.int/edocs/lexdocs/laws/fr/tn/tn034fr\.pdf\?[^\"'\s]+")
EXPECTED_SHA256 = "66a915c1d781fbc2e802be64f1538c4e9efe57f144437144b58eb58044854659"
EXPECTED_PAGES = 204
HEADERS = {"User-Agent": "Mozilla/5.0 (LexiRAG academic project)"}


def fetch_signed_url(session: requests.Session) -> str:
    resp = session.get(RECORD_URL, timeout=60)
    resp.raise_for_status()
    match = PDF_PATTERN.search(resp.text)
    if not match:
        raise RuntimeError("Lien PDF introuvable sur la page WIPO Lex (structure modifiée ?).")
    return html.unescape(match.group(0))


def verify_pdf(path: Path) -> None:
    import pymupdf

    with open(path, "rb") as f:
        if f.read(5) != b"%PDF-":
            raise RuntimeError(f"{path} n'est pas un PDF (accès refusé ?).")
    with pymupdf.open(path) as doc:
        first = doc[0].get_text()
        if "Code des Obligations" not in first or "REPUBLIQUE TUNISIENNE" not in first:
            raise RuntimeError("La page de titre ne correspond pas au COC tunisien.")
        if doc.page_count != EXPECTED_PAGES:
            print(f"[avertissement] {doc.page_count} pages (attendu {EXPECTED_PAGES}).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-télécharger même si le fichier existe")
    args = parser.parse_args()
    target = get_settings().raw_pdf_path
    if target.exists() and not args.force:
        print(f"Déjà présent : {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with requests.Session() as s:
            s.headers.update(HEADERS)
            url = fetch_signed_url(s)
            resp = s.get(url, timeout=120)
            resp.raise_for_status()
            tmp = target.with_suffix(".part")
            tmp.write_bytes(resp.content)
            tmp.replace(target)
        print(f"Téléchargé : {target} ({target.stat().st_size} octets)")

    verify_pdf(target)
    digest = file_sha256(target)
    status = "identique à la référence" if digest == EXPECTED_SHA256 else "DIFFÉRENT de la référence"
    print(f"SHA-256 {digest} ({status})")
    print("Source :", RECORD_URL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
