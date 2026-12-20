#!/usr/bin/env python3
"""J7 Step 1: the fixed literature search (revision/prespec/J7_audit_protocol.md).

Runs the eight pre-specified queries against the Semantic Scholar Graph API
(paper/search/bulk, title+abstract match, years 2022-2026), archives every raw
response, and keeps papers whose venue matches the fixed venue list below.
Opens no code repository. Outputs (never overwritten):
  revision/audit/search_<date>.json   raw responses
  revision/audit/frame_<date>.csv     deduplicated sampling frame
"""

import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision" / "audit"
API = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
FIELDS = "title,venue,publicationVenue,year,externalIds,url,abstract,openAccessPdf"
YEARS = "2022-2026"
QUERIES = [
    '"attention head ablation"',
    '"ablating attention heads"',
    '"head ablation" + transformer',
    '"activation patching"',
    '"path patching"',
    '"circuit discovery" + language + model',
    '"mean ablation" + attention',
    '"attention heads" + causal + intervention',
]
# Venue rule: case-insensitive match of the full names (substring) or the exact
# short names against `venue` and publicationVenue name / alternate names.
VENUE_FULL = {
    "NeurIPS": ["neural information processing systems"],
    "ICML": ["international conference on machine learning"],
    "ICLR": ["international conference on learning representations"],
    "ACL": ["annual meeting of the association for computational linguistics"],
    "EMNLP": ["empirical methods in natural language processing"],
    "NAACL": ["north american chapter of the association for computational linguistics"],
    "Findings": ["findings of the association for computational linguistics"],
    "BlackboxNLP": ["blackboxnlp", "analyzing and interpreting neural networks for nlp"],
}
VENUE_SHORT = {"neurips": "NeurIPS", "nips": "NeurIPS", "icml": "ICML", "iclr": "ICLR",
               "acl": "ACL", "emnlp": "EMNLP", "naacl": "NAACL", "blackboxnlp": "BlackboxNLP"}


def venue_label(p):
    names = [p.get("venue") or ""]
    pv = p.get("publicationVenue") or {}
    names += [pv.get("name") or ""] + list(pv.get("alternate_names") or [])
    for n in names:
        low = n.strip().lower()
        if low in VENUE_SHORT:
            return VENUE_SHORT[low]
        for lab, pats in VENUE_FULL.items():
            if any(pt in low for pt in pats):
                return lab
    return None


def fetch(url, tries=8):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-audit-script"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except Exception as e:  # 429s and transient errors: back off
            wait = min(60, 2 ** k * 2)
            print(f"  retry {k + 1} after {e!s:.80} (sleep {wait}s)", flush=True)
            time.sleep(wait)
    raise SystemExit(f"failed: {url}")


def main():
    tag = date.today().isoformat()
    OUT.mkdir(parents=True, exist_ok=True)
    raw_path, frame_path = OUT / f"search_{tag}.json", OUT / f"frame_{tag}.csv"
    if raw_path.exists() or frame_path.exists():
        raise SystemExit("refusing to overwrite today's search outputs")
    raw = {"run_utc": datetime.now(timezone.utc).isoformat(), "api": API, "years": YEARS,
           "fields": FIELDS, "queries": {}}
    frame = {}
    for q in QUERIES:
        pages, token = [], None
        while True:
            params = {"query": q, "year": YEARS, "fields": FIELDS}
            if token:
                params["token"] = token
            d = fetch(API + "?" + urllib.parse.urlencode(params))
            pages.append(d)
            for p in d.get("data") or []:
                lab = venue_label(p)
                if lab is None:
                    continue
                e = frame.setdefault(p["paperId"], {
                    "paperId": p["paperId"], "title": p.get("title"), "year": p.get("year"),
                    "venue_label": lab, "venue": p.get("venue"),
                    "arxiv": (p.get("externalIds") or {}).get("ArXiv"),
                    "doi": (p.get("externalIds") or {}).get("DOI"), "url": p.get("url"),
                    "queries": []})
                e["queries"].append(q)
            token = d.get("token")
            time.sleep(1.5)
            if not token:
                break
        raw["queries"][q] = {"total": pages[0].get("total"), "pages": pages}
        n_in = sum(1 for e in frame.values() if q in e["queries"])
        print(f"{q}: total {pages[0].get('total')}, in venue list {n_in}", flush=True)
    with open(raw_path, "x") as f:
        json.dump(raw, f)
    with open(frame_path, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["paperId", "title", "year", "venue_label", "venue", "arxiv",
                                          "doi", "url", "queries"])
        w.writeheader()
        for e in sorted(frame.values(), key=lambda e: (e["year"] or 0, e["title"] or "")):
            w.writerow({**e, "queries": " | ".join(e["queries"])})
    by_venue = {}
    for e in frame.values():
        by_venue[e["venue_label"]] = by_venue.get(e["venue_label"], 0) + 1
    print(f"frame: {len(frame)} papers {by_venue}")


if __name__ == "__main__":
    sys.exit(main())
