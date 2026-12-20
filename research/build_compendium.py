#!/usr/bin/env python3
"""Deterministic assembly + verification for 100_COMPLETE_TECHNICAL_COMPENDIUM.md.
Parses manifest.json (54 unique KEEP dossier files), asserts every primary ID has
exactly one ### [ID] section across digest_parts/pillar_1..7.md, checks merged
aliases ([B13] in [P03], [B17] in [B16]), flags short entries, then concatenates
header+TOC + pillars + REF appendix + 99_MAP Section 5 into the final compendium.
UTF-8 everywhere.
"""
import json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARTS = ROOT / "digest_parts"
OUT = ROOT / "100_COMPLETE_TECHNICAL_COMPENDIUM.md"
HEADING_RE = re.compile(r"^### \[([A-Z][0-9]+)\]", re.M)

def main():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    keeps = [m for m in manifest if m.get("triage_decision") == "KEEP"]
    # unique dossier_path -> (primary_id, pillar, title, aliases)
    uniq = {}
    order = []
    for m in keeps:
        p = m["dossier_path"]
        if p not in uniq:
            uniq[p] = {"primary": m["id"], "pillar": m["pillar"], "title": m["title"], "aliases": []}
            order.append(p)
        else:
            uniq[p]["aliases"].append(m["id"])
    expected_ids = [uniq[p]["primary"] for p in order]
    alias_map = {uniq[p]["primary"]: uniq[p]["aliases"] for p in order if uniq[p]["aliases"]}
    assert len(expected_ids) == 54, f"expected 54 unique dossiers, got {len(expected_ids)}"

    pillar_texts = {}
    for n in range(1, 8):
        f = PARTS / f"pillar_{n}.md"
        assert f.exists(), f"MISSING {f}"
        pillar_texts[n] = f.read_text(encoding="utf-8")

    # collect headings + section byte sizes (section = heading line .. next ### heading)
    found = []          # (id, pillar)
    sections = {}       # id -> section text
    per_pillar_bytes = {}
    short_flags = []
    for n in range(1, 8):
        text = pillar_texts[n]
        per_pillar_bytes[n] = len(text.encode("utf-8"))
        matches = list(HEADING_RE.finditer(text))
        for i, mt in enumerate(matches):
            did = mt.group(1)
            found.append((did, n))
            start = mt.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            # trim trailing pillar-insights block from last section byte count
            seg = text[start:end]
            ins = seg.find("\n### Pillar ")
            if ins > 0:
                seg = seg[:ins]
            sections[did] = seg
            b = len(seg.encode("utf-8"))
            if b < 1200:
                short_flags.append((did, b))
    found_ids = [d for d, _ in found]
    missing = sorted(set(expected_ids) - set(found_ids))
    dupes = sorted([d for d, c in Counter(found_ids).items() if c > 1])
    alias_missing = []
    for primary, aliases in alias_map.items():
        for a in aliases:
            if primary not in sections or f"[{a}]" not in sections[primary]:
                alias_missing.append(f"{a} (merged into {primary}) not found in [{primary}] section")
    print(f"unique_keep_dossiers_expected: 54 | found_in_compendium: {len(set(found_ids))} | missing: {missing} | duplicates: {dupes}")
    print(f"merged_aliases_expected: {alias_map} | alias_missing: {alias_missing}")
    if missing or dupes or alias_missing:
        print("FAIL: coverage assertion failed", file=sys.stderr)
        sys.exit(1)
    # per-pillar stats
    id_pillar = {d: n for d, n in found}
    for n in range(1, 8):
        ids = [d for d in expected_ids if id_pillar.get(d) == n]
        # expected-by-manifest pillar check
        exp_ids = [uniq[p]["primary"] for p in order if uniq[p]["pillar"] == n]
        sizes = [len(sections[d].encode("utf-8")) for d in ids if d in sections]
        avg = sum(sizes) / len(sizes) if sizes else 0
        print(f"Pillar {n}: file_bytes={per_pillar_bytes[n]} headings={len(ids)} expected_by_manifest={len(exp_ids)} "
              f"avg_bytes_per_dossier={avg:.0f} min_bytes={min(sizes) if sizes else 0} pillar_mismatch={[d for d in ids if d not in exp_ids]}")
    print(f"short_entries_lt_1200B: {short_flags if short_flags else 'none'}")
    all_sizes = [len(s.encode('utf-8')) for s in sections.values()]
    print(f"ALL: dossiers={len(all_sizes)} total_section_bytes={sum(all_sizes)} avg={sum(all_sizes)/len(all_sizes):.0f} min={min(all_sizes)} max={max(all_sizes)}")

    # REF appendix + cross-pillar section (99_RESEARCH_MAP.md Section 5 verbatim)
    app_path = PARTS / "appendix_ref_only.md"
    assert app_path.exists(), "MISSING appendix_ref_only.md"
    appendix = app_path.read_text(encoding="utf-8")
    map_text = (ROOT / "99_RESEARCH_MAP.md").read_text(encoding="utf-8")
    m5 = re.search(r"^## 5\. Contradictions.*?^(?=## 6\.)", map_text, re.S | re.M)
    assert m5, "99_RESEARCH_MAP.md Section 5 not found"
    sec5 = m5.group(0).replace("## 5. Contradictions, Benchmaxxing Traps & Open Gaps",
                                "## Appendix B — Cross-Pillar Contradictions, Open Gaps & Architect Review Checklist", 1)
    # deterministic checklist: first sentence of each bold bullet under the three §5 subsections
    checklist = []
    for line in sec5.splitlines():
        if line.startswith("- **"):
            txt = re.sub(r"[*`]", "", line[2:]).strip()
            first = re.split(r"(?<=[.;])\s", txt)[0]
            checklist.append(f"- [ ] Resolve/check: {first if len(first) < 220 else first[:217] + '...'}")
    checklist_block = "\n### Architect Review Checklist (auto-derived from §5 bullets above — verify against dossiers)\n" + "\n".join(checklist[:40]) + "\n"

    body_parts = [pillar_texts[n].rstrip() for n in range(1, 8)]
    body = "\n\n".join(body_parts) + "\n\n---\n\n" + appendix.rstrip() + "\n\n---\n\n" + sec5.rstrip() + "\n" + checklist_block

    def toc_lines(line_of):
        lines = ["## Coverage Manifest & Table of Contents (auto-generated)",
                 f"Unique KEEP dossiers: 54 (56 KEEP manifest entries; merged aliases: {', '.join(f'{a} in [{p}]' for p, al in alias_map.items() for a in al)}). Line numbers refer to this file.",
                 ""]
        cur = None
        for did in expected_ids:
            p = id_pillar[did]
            if p != cur:
                cur = p
                lines.append(f"\n### Pillar {p}")
            title = uniq[[k for k in order if uniq[k]['primary'] == did][0]]["title"]
            lines.append(f"- [{did}] {title} — line {line_of.get(did, '?')}")
        lines.append("")
        return lines

    header_pre = [
        "# 100 — Complete Technical Compendium of All 54 Audited KEEP Dossiers",
        "",
        "Zero-loss compilation of all 54 unique audited KEEP dossiers (56 KEEP manifest entries; "
        "[B13] merged into [P03], [B17] merged into [B16]) plus high-leverage REF_ONLY appendix. "
        "Every equation, number, tag (Self-Reported / Independent / DERIVED) and [NOT STATED] flag traces to the source dossier in research/papers/ or research/blogs_and_repos/. "
        "Assembled deterministically by research/build_compendium.py from research/digest_parts/pillar_1.md..pillar_7.md + appendix_ref_only.md (no LLM re-copying at assembly).",
        "",
    ]
    # two-pass: placeholder TOC with identical line count, measure, regenerate
    placeholder = {d: "?" for d in expected_ids}
    assembled = "\n".join(header_pre + toc_lines(placeholder)) + "\n" + body
    line_of = {}
    for mt in HEADING_RE.finditer(assembled):
        line_of.setdefault(mt.group(1), assembled.count("\n", 0, mt.start()) + 1)
    assembled = "\n".join(header_pre + toc_lines(line_of)) + "\n" + body
    # re-verify line numbers stable
    line_of2 = {}
    for mt in HEADING_RE.finditer(assembled):
        line_of2.setdefault(mt.group(1), assembled.count("\n", 0, mt.start()) + 1)
    assert line_of == line_of2, "TOC line numbers unstable"
    OUT.write_text(assembled, encoding="utf-8", newline="\n")
    data = assembled.encode("utf-8")
    print(f"FINAL: {OUT} bytes={len(data)} lines={assembled.count(chr(10)) + 1}")
    print(f"per_dossier_section_bytes min={min(all_sizes)} avg={sum(all_sizes)/len(all_sizes):.0f} max={max(all_sizes)} short_lt1200={short_flags if short_flags else 'none'}")

if __name__ == "__main__":
    main()
