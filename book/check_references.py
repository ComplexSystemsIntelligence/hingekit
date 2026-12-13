"""Check the DOIs of the bibliography against Crossref.

For every entry of book/references.bib with a DOI the script asks the Crossref
REST API for the registered metadata and compares the title (and the year) with
the bibliography; for every entry without a DOI it searches Crossref by title,
first author and year and reports the best candidate, so that missing DOIs can
be added. The report is written as a Markdown table to the standard output and,
when it runs in GitHub Actions, to the job summary.

Usage: python book/check_references.py [--strict]
"""

from __future__ import annotations

import difflib
import json
import os
import pathlib
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

BIB = pathlib.Path(__file__).resolve().parent / "references.bib"
API = "https://api.crossref.org/works"
HEADERS = {"User-Agent": "hingekit-reference-check (https://github.com/ComplexSystemsIntelligence/hingekit)"}


def entries(text: str) -> list[dict]:
    out = []
    for chunk in re.split(r"\n(?=@)", text):
        m = re.match(r"\s*@(\w+)\{([^,]+),", chunk)
        if not m:
            continue
        fields = {}
        for f in ("title", "author", "year", "doi", "journal", "url", "howpublished"):
            mm = re.search(rf"\b{f}\s*=\s*\{{((?:[^{{}}]|\{{[^{{}}]*\}})*)\}}", chunk, re.S)
            if mm:
                fields[f] = " ".join(mm.group(1).split())
        out.append({"type": m.group(1).lower(), "key": m.group(2).strip(), **fields})
    return out


def plain(s: str) -> str:
    s = re.sub(r"\\[a-zA-Z]+\s*", "", s or "")
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def get(url: str) -> dict | None:
    req = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 + 3 * attempt)
        except Exception:
            time.sleep(2 + 3 * attempt)
    return None


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, plain(a), plain(b)).ratio()


def main() -> int:
    strict = "--strict" in sys.argv
    rows, bad = [], 0
    for e in entries(BIB.read_text(encoding="utf-8")):
        if e.get("doi"):
            data = get(f"{API}/{urllib.parse.quote(e['doi'])}")
            if data is None:
                # not a Crossref DOI: DataCite (Zenodo, ...) or another agency; is it registered at all?
                dc = get(f"https://api.datacite.org/dois/{urllib.parse.quote(e['doi'])}")
                if dc is not None:
                    attrs = dc.get("data", {}).get("attributes", {})
                    title = " ".join(t.get("title", "") for t in attrs.get("titles", [])[:1])
                    sim = similarity(e.get("title", ""), title)
                    rows.append((e["key"], e["doi"], "ok (DataCite)" if sim >= 0.5 else "CHECK", f"{sim:.2f}",
                                 f"{title[:70]} ({attrs.get('publicationYear')})"))
                    bad += sim < 0.5
                    continue
                h = get(f"https://doi.org/api/handles/{urllib.parse.quote(e['doi'])}")
                if h is not None and h.get("responseCode") == 1:
                    rows.append((e["key"], e["doi"], "registered (other agency)", "", ""))
                else:
                    rows.append((e["key"], e["doi"], "NOT FOUND", "", ""))
                    bad += 1
                continue
            msg = data["message"]
            title = " ".join(msg.get("title") or [""])
            year = (msg.get("issued", {}).get("date-parts") or [[None]])[0][0]
            sim = similarity(e.get("title", ""), title)
            ok = sim >= 0.6 and (not e.get("year") or year is None or abs(int(e["year"]) - int(year)) <= 1)
            bad += not ok
            rows.append((e["key"], e["doi"], "ok" if ok else "CHECK", f"{sim:.2f}", f"{title[:70]} ({year})"))
        else:
            first = plain(e.get("author", "").split(" and ")[0]).split(" ")[0] if e.get("author") else ""
            q = urllib.parse.urlencode({"query.bibliographic": f"{plain(e.get('title', ''))} {first} {e.get('year', '')}",
                                        "rows": 1})
            data = get(f"{API}?{q}")
            items = (data or {}).get("message", {}).get("items", [])
            if items:
                it = items[0]
                title = " ".join(it.get("title") or [""])
                sim = similarity(e.get("title", ""), title)
                cand = it.get("DOI", "") if sim >= 0.8 else ""
                rows.append((e["key"], "-", "candidate" if cand else "no DOI", f"{sim:.2f}",
                             f"{cand} {title[:60]}" if cand else (e.get("url") or e.get("howpublished") or "")))
            else:
                rows.append((e["key"], "-", "no DOI", "", e.get("url") or e.get("howpublished") or ""))
        time.sleep(0.3)
    lines = ["| key | DOI | status | title similarity | Crossref |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {d} | {s} | {m} | {t} |" for k, d, s, m, t in rows]
    n_doi = sum(1 for r in rows if r[1] != "-")
    lines += ["", f"{len(rows)} entries, {n_doi} with DOI, {bad} to check."]
    report = "\n".join(lines)
    print(report)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write("## Bibliography DOI check\n\n" + report + "\n")
    return 1 if (strict and bad) else 0


if __name__ == "__main__":
    raise SystemExit(main())
