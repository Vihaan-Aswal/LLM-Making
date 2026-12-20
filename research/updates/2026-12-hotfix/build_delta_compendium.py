#!/usr/bin/env python3
"""Deterministic zero-loss delta compendium builder for BATCH_TAG 2026-12-hotfix.
Reads root manifest sweep_batch entries, asserts U01..U05, assembles dossiers verbatim.
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # research/.. -> workspace root
# __file__ = <root>/research/updates/2026-12-hotfix/build_delta_compendium.py
HOTFIX = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(os.path.dirname(HOTFIX))
MANIFEST = os.path.join(RESEARCH, "manifest.json")
OUT = os.path.join(HOTFIX, "DELTA_COMPENDIUM_2026-12-hotfix.md")
EXPECTED = ["U01", "U02", "U03", "U04", "U05", "U06"]

def main():
    with open(MANIFEST, encoding="utf-8-sig") as f:
        manifest = json.load(f)
    entries = [e for e in manifest if e.get("sweep_batch") == "2026-12-hotfix"]
    found = sorted(e["id"] for e in entries)
    missing = [i for i in EXPECTED if i not in found]
    extra = [i for i in found if i not in EXPECTED]
    print(f"expected: {len(EXPECTED)} | found: {len(found)} | missing: {missing}")
    if extra:
        print(f"extra (unexpected): {extra}")
    assert not missing and not extra and len(found) == 6, "ID assertion failed"

    by_id = {e["id"]: e for e in entries}
    parts = []
    parts.append("# DELTA COMPENDIUM — 2026-12-hotfix (BATCH_TAG: 2026-12-hotfix)\n")
    parts.append("Zero-loss assembly: the 5 audited hotfix dossiers below are reproduced verbatim from `research/updates/2026-12-hotfix/dossiers/`. Original Dec 13 dossiers in `research/papers/` and `research/blogs_and_repos/` are untouched. Manifest source: `research/manifest.json` entries with `\"sweep_batch\": \"2026-12-hotfix\"`.\n")
    parts.append("| ID | Title | Score | Triage | Audit | Dossier | Bytes |")
    parts.append("|---|---|---|---|---|---|---|")
    dossiers = {}
    for uid in EXPECTED:
        e = by_id[uid]
        path = os.path.join(ROOT, e["dossier_path"])
        with open(path, encoding="utf-8") as f:
            dossiers[uid] = f.read()
        size = os.path.getsize(path)
        parts.append(f"| {uid} | {e['title']} | {e['score']} | {e['triage_decision']} | {e['audit_status']} | `{e['dossier_path']}` | {size} |")
    parts.append("")
    for uid in EXPECTED:
        e = by_id[uid]
        parts.append(f"\n---\n\n## COMPENDIUM ENTRY {uid} — {e['title']}\n")
        parts.append(f"- Manifest triage: **{e['triage_decision']}** (score {e['score']}) | Audit: **{e['audit_status']}** | Pillar {e['pillar']} | {e['origin']} | {e['year_month']} | {e['url']}\n")
        parts.append(dossiers[uid].rstrip())
        parts.append("")
    text = "\n".join(parts) + "\n"
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"compendium: {OUT} ({os.path.getsize(OUT)} bytes, utf-8)")
    print(f"manifest: {MANIFEST} ({os.path.getsize(MANIFEST)} bytes)")
    for uid in EXPECTED:
        p = os.path.join(ROOT, by_id[uid]["dossier_path"])
        print(f"{uid}: {os.path.getsize(p)} bytes | {by_id[uid]['dossier_path']}")
    # zero-loss check: every dossier body appears verbatim in compendium
    for uid in EXPECTED:
        assert dossiers[uid].rstrip() in text, f"zero-loss check failed for {uid}"
    print("zero-loss check: PASS (6/6 dossier bodies verbatim in compendium)")

if __name__ == "__main__":
    main()
