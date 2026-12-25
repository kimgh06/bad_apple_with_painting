"""Build a title-based nudity exclusion list and standalone HTML review sheet.

Reads data/catalog.json (deduplicated by parent_key) and scans titles only.
Religious art and babies/putti/cherubs are allowed (not auto-excluded).
Ambiguous titles (e.g. Bathsheba, or adult-nude keyword overlapping with an
allow-list term such as Cupid/Putti) appear unchecked in the review HTML.

Outputs:
  - data/meta/exclude_keys.json   (sorted JSON array of excluded parent_key strings)
  - output/nudity_review.html     (standalone dark-mode visual review gallery)
"""

from __future__ import annotations

import argparse
from collections import Counter
import html
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG = ROOT / "data" / "catalog.json"
DEFAULT_EXCLUDE_JSON = ROOT / "data" / "meta" / "exclude_keys.json"
DEFAULT_REVIEW_HTML = ROOT / "output" / "nudity_review.html"

# Religious art and baby/putti/cherub titles that must NOT be auto-excluded.
ALLOW_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("crucifixion", re.compile(r"\bcrucifixion\b", re.I)),
    ("lamentation", re.compile(r"\blamentation\b", re.I)),
    ("pieta", re.compile(r"\bpiet[aà]\b", re.I)),
    ("deposition", re.compile(r"\bdeposition\b", re.I)),
    ("flagellation", re.compile(r"\bflagellation\b", re.I)),
    ("saint sebastian", re.compile(r"\bsaint sebastian\b|\bst\.?\s+sebastian\b", re.I)),
    ("putti/putto", re.compile(r"\bputt[io]\b", re.I)),
    ("cupid", re.compile(r"\bcupid\b", re.I)),
    ("cherub", re.compile(r"\bcherub(s|im)?\b", re.I)),
    ("infant", re.compile(r"\binfant\b", re.I)),
    ("christ child", re.compile(r"\bchrist child\b", re.I)),
    ("madonna", re.compile(r"\bmadonna\b", re.I)),
    ("virgin and child", re.compile(r"\bvirgin and child\b", re.I)),
    (
        "temptation of saint anthony",
        re.compile(r"\btemptation of saint anthony\b|\btemptation of st\.?\s+anthony\b", re.I),
    ),
    ("temptation of christ", re.compile(r"\btemptation of christ\b", re.I)),
    ("dream of the doctor", re.compile(r"\bdream of the doctor\b", re.I)),
]

# Ambiguous titles kept out of auto-exclude, shown unchecked for quick visual review.
REVIEW_ONLY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("bathsheba", re.compile(r"\bbathsheba\b", re.I)),
]

# High-confidence adult nude title keywords (word-boundary, case-insensitive).
EXCLUDE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("nude", re.compile(r"\bnude(s)?\b", re.I)),
    ("naked", re.compile(r"\bnaked\b", re.I)),
    ("venus", re.compile(r"\bvenus\b", re.I)),
    ("adam and eve", re.compile(r"\badam and eve\b", re.I)),
    ("creation of eve", re.compile(r"\bcreation of eve\b", re.I)),
    # Word-boundary regex already avoids evening/event/ever; keep explicit guard list too.
    ("eve", re.compile(r"\beve\b(?!ning|nt|r)", re.I)),
    ("susanna", re.compile(r"\bsusanna\b", re.I)),
    ("danae", re.compile(r"\bdana[eë]\b", re.I)),
    ("leda", re.compile(r"\bleda\b", re.I)),
    ("three graces", re.compile(r"\bthree graces\b", re.I)),
    ("judgment of paris", re.compile(r"\bjudg(e)?ment of paris\b", re.I)),
    ("bacchanal", re.compile(r"\bbacchanal\b", re.I)),
    ("mars and venus", re.compile(r"\bmars and venus\b", re.I)),
    ("bathing", re.compile(r"\bbathing\b", re.I)),
    ("bath house", re.compile(r"\bbath\s*house\b", re.I)),
    ("nymph", re.compile(r"\bnymph(s)?\b", re.I)),
    ("toilet of venus", re.compile(r"\btoilet of venus\b", re.I)),
    ("reclining woman", re.compile(r"\breclining woman\b", re.I)),
    ("expulsion from paradise", re.compile(r"\bexpulsion from paradise\b", re.I)),
]


def load_unique_artworks(catalog_path: Path) -> dict[str, dict]:
    with catalog_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    items = data.get("items", [])
    by_parent: dict[str, dict] = {}
    for item in items:
        pk = item.get("parent_key")
        if not pk or pk in by_parent:
            continue
        by_parent[pk] = item
    return by_parent


def classify_title(title: str) -> tuple[str, list[str], list[str]]:
    """Return (status, matched_keywords, allow_hits).

    status is one of: 'exclude', 'review_allow', 'review_ambiguous', 'ok'.
    """
    matched_kw: list[str] = []
    for name, rx in EXCLUDE_PATTERNS:
        if rx.search(title):
            matched_kw.append(name)

    matched_review: list[str] = []
    for name, rx in REVIEW_ONLY_PATTERNS:
        if rx.search(title):
            matched_review.append(name)

    allow_hits: list[str] = []
    for name, rx in ALLOW_PATTERNS:
        if rx.search(title):
            allow_hits.append(name)

    if matched_kw:
        if allow_hits:
            return "review_allow", matched_kw, allow_hits
        return "exclude", matched_kw, allow_hits

    if matched_review:
        return "review_ambiguous", matched_review, allow_hits

    return "ok", [], allow_hits


def resolve_image_paths(rel_path: str) -> tuple[str, str]:
    """Return (primary_src, fallback_src) relative to output/nudity_review.html."""
    clean = rel_path.lstrip("/")
    thumb_disk = ROOT / "data" / "thumbs" / clean
    raw_disk = ROOT / clean
    thumb_url = "../data/thumbs/" + clean
    raw_url = "../" + clean
    if thumb_disk.exists():
        return thumb_url, raw_url
    if raw_disk.exists():
        return raw_url, raw_url
    return thumb_url, raw_url


def build_card_html(entry: dict) -> str:
    pk = entry["parent_key"]
    title = entry["title"]
    artist = entry["artist_raw"]
    date_display = entry.get("date_display", "")
    status = entry["status"]
    keywords = entry["keywords"]
    allow_hits = entry["allow_hits"]
    primary_src, fallback_src = resolve_image_paths(entry["rel_path"])

    checked_attr = ""
    if status == "exclude":
        checked_attr = " checked"

    card_cls = "card"
    if status == "exclude":
        card_cls = "card is-excluded"
    elif status == "review_allow":
        card_cls = "card is-review-allow"
    else:
        card_cls = "card is-review-ambiguous"

    status_label = "Ambiguous (unchecked)"
    if status == "exclude":
        status_label = "Auto-excluded"
    elif status == "review_allow":
        status_label = "Allow-list skip"

    kw_badges = "".join(
        '<span class="badge badge-kw">' + html.escape(k) + "</span>"
        for k in keywords
    )
    allow_badges = "".join(
        '<span class="badge badge-allow">allow: ' + html.escape(a) + "</span>"
        for a in allow_hits
    )

    meta_line = html.escape(artist)
    if date_display:
        meta_line = meta_line + " · " + html.escape(date_display)

    return (
        f'<article class="{card_cls}" data-key="{html.escape(pk)}" '
        f'data-status="{html.escape(status)}" '
        f'data-search="{html.escape((pk + " " + title + " " + artist + " " + " ".join(keywords) + " " + " ".join(allow_hits)).lower())}">'
        f'  <label class="card-img-wrap">'
        f'    <input type="checkbox" class="exclude-cb" value="{html.escape(pk)}"{checked_attr}>'
        f'    <span class="check-pill">{html.escape(status_label)}</span>'
        f'    <img loading="lazy" src="{html.escape(primary_src)}" '
        f'data-fallback="{html.escape(fallback_src)}" '
        f'alt="{html.escape(title)}" '
        f'onerror="if(!this.dataset.fellBack){{this.dataset.fellBack=\'1\';this.src=this.dataset.fallback;}}">'
        f'  </label>'
        f'  <div class="card-body">'
        f'    <div class="card-title" title="{html.escape(title)}">{html.escape(title)}</div>'
        f'    <div class="card-meta">{meta_line}</div>'
        f'    <div class="card-key">{html.escape(pk)}</div>'
        f'    <div class="badges">{kw_badges}{allow_badges}</div>'
        f'  </div>'
        f'</article>'
    )


def render_review_html(
    entries: list[dict],
    total_artworks: int,
    excluded_count: int,
    ambiguous_count: int,
    allow_skip_count: int,
) -> str:
    cards_html = "\n".join(build_card_html(e) for e in entries)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nudity Exclusion Review</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0f1115;
    --panel: #171a21;
    --card: #1d212b;
    --border: #2c3342;
    --text: #e8ecf3;
    --muted: #98a2b3;
    --accent: #ef4444;
    --accent-bg: rgba(239, 68, 68, 0.16);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.16);
    --green: #22c55e;
    --green-bg: rgba(34, 197, 94, 0.14);
    --btn: #3b82f6;
    --btn-hover: #2563eb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
  }}
  header {{
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(15, 17, 21, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 14px 20px;
  }}
  .header-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    justify-content: space-between;
  }}
  h1 {{
    margin: 0;
    font-size: 18px;
    font-weight: 600;
  }}
  .stats {{
    color: var(--muted);
    font-size: 13px;
    margin-top: 4px;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}
  input[type="search"], button, select {{
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 11px;
    font-size: 13px;
  }}
  input[type="search"] {{
    min-width: 220px;
  }}
  button {{
    cursor: pointer;
  }}
  button:hover {{
    border-color: #4b5563;
  }}
  button.primary {{
    background: var(--btn);
    border-color: var(--btn);
    color: #fff;
    font-weight: 600;
  }}
  button.primary:hover {{
    background: var(--btn-hover);
  }}
  main {{
    padding: 18px 20px 60px;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
    gap: 14px;
  }}
  .card {{
    background: var(--card);
    border: 2px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: border-color 0.12s ease, opacity 0.12s ease;
  }}
  .card.is-excluded {{
    border-color: var(--accent);
  }}
  .card.is-review-allow {{
    border-color: #2f5e42;
  }}
  .card.is-review-ambiguous {{
    border-color: #6b5323;
  }}
  .card.is-hidden {{
    display: none;
  }}
  .card-img-wrap {{
    position: relative;
    display: block;
    background: #0a0c10;
    aspect-ratio: 4 / 3;
    overflow: hidden;
    cursor: pointer;
  }}
  .card-img-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }}
  .exclude-cb {{
    position: absolute;
    top: 8px;
    left: 8px;
    width: 20px;
    height: 20px;
    accent-color: var(--accent);
    cursor: pointer;
    z-index: 2;
  }}
  .check-pill {{
    position: absolute;
    top: 8px;
    right: 8px;
    font-size: 11px;
    font-weight: 600;
    padding: 3px 7px;
    border-radius: 999px;
    background: rgba(0, 0, 0, 0.72);
    color: var(--text);
    z-index: 2;
  }}
  .card.is-excluded .check-pill {{
    background: rgba(239, 68, 68, 0.88);
    color: #fff;
  }}
  .card-body {{
    padding: 10px 12px 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    flex: 1;
  }}
  .card-title {{
    font-size: 13px;
    font-weight: 600;
    line-height: 1.3;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }}
  .card-meta {{
    font-size: 12px;
    color: var(--muted);
  }}
  .card-key {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: #7d899c;
  }}
  .badges {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    margin-top: auto;
    padding-top: 6px;
  }}
  .badge {{
    font-size: 11px;
    padding: 2px 6px;
    border-radius: 4px;
  }}
  .badge-kw {{
    background: var(--accent-bg);
    color: #fca5a5;
  }}
  .badge-allow {{
    background: var(--green-bg);
    color: #86efac;
  }}
</style>
</head>
<body>
<header>
  <div class="header-row">
    <div>
      <h1>Nudity Exclusion Review</h1>
      <div class="stats" id="stats">
        Catalog: {total_artworks} artworks · Auto-excluded: {excluded_count} · Ambiguous (Bathsheba): {ambiguous_count} · Allow-list skipped: {allow_skip_count} · Selected: <strong id="selected-count">{excluded_count}</strong>
      </div>
    </div>
    <div class="controls">
      <select id="filter-status" aria-label="Filter status">
        <option value="all">All flagged ({len(entries)})</option>
        <option value="exclude">Auto-excluded ({excluded_count})</option>
        <option value="review_ambiguous">Ambiguous / Bathsheba ({ambiguous_count})</option>
        <option value="review_allow">Allow-list skipped ({allow_skip_count})</option>
        <option value="checked">Currently checked</option>
        <option value="unchecked">Currently unchecked</option>
      </select>
      <input type="search" id="search" placeholder="Search title, artist, key, keyword...">
      <button type="button" id="btn-reset">Reset defaults</button>
      <button type="button" class="primary" id="btn-download">Download exclude_keys.json</button>
    </div>
  </div>
</header>
<main>
  <div class="grid" id="grid">
{cards_html}
  </div>
</main>
<script>
(function() {{
  const cards = Array.from(document.querySelectorAll('.card'));
  const selectedCountEl = document.getElementById('selected-count');
  const filterEl = document.getElementById('filter-status');
  const searchEl = document.getElementById('search');
  const downloadBtn = document.getElementById('btn-download');
  const resetBtn = document.getElementById('btn-reset');

  function updateCardState(card) {{
    const cb = card.querySelector('.exclude-cb');
    const pill = card.querySelector('.check-pill');
    if (cb.checked) {{
      card.classList.add('is-excluded');
      pill.textContent = 'Excluded';
    }} else {{
      card.classList.remove('is-excluded');
      if (card.dataset.status === 'review_allow') {{
        pill.textContent = 'Allow-list skip';
      }} else if (card.dataset.status === 'review_ambiguous') {{
        pill.textContent = 'Ambiguous (unchecked)';
      }} else {{
        pill.textContent = 'Kept';
      }}
    }}
  }}

  function getSelectedKeys() {{
    const keys = [];
    for (const card of cards) {{
      const cb = card.querySelector('.exclude-cb');
      if (cb.checked) {{
        keys.push(cb.value);
      }}
    }}
    keys.sort();
    return keys;
  }}

  function updateStats() {{
    selectedCountEl.textContent = String(getSelectedKeys().length);
  }}

  function applyFilters() {{
    const statusFilter = filterEl.value;
    const query = searchEl.value.trim().toLowerCase();
    for (const card of cards) {{
      const cb = card.querySelector('.exclude-cb');
      let show = true;
      if (statusFilter === 'checked') {{
        show = cb.checked;
      }} else if (statusFilter === 'unchecked') {{
        show = !cb.checked;
      }} else if (statusFilter !== 'all') {{
        show = card.dataset.status === statusFilter;
      }}
      if (show && query) {{
        show = card.dataset.search.includes(query);
      }}
      if (show) {{
        card.classList.remove('is-hidden');
      }} else {{
        card.classList.add('is-hidden');
      }}
    }}
  }}

  for (const card of cards) {{
    const cb = card.querySelector('.exclude-cb');
    cb.addEventListener('change', function() {{
      updateCardState(card);
      updateStats();
      if (filterEl.value === 'checked' || filterEl.value === 'unchecked') {{
        applyFilters();
      }}
    }});
    updateCardState(card);
  }}

  filterEl.addEventListener('change', applyFilters);
  searchEl.addEventListener('input', applyFilters);

  resetBtn.addEventListener('click', function() {{
    for (const card of cards) {{
      const cb = card.querySelector('.exclude-cb');
      cb.checked = card.dataset.status === 'exclude';
      updateCardState(card);
    }}
    updateStats();
    applyFilters();
  }});

  downloadBtn.addEventListener('click', function() {{
    const keys = getSelectedKeys();
    const blob = new Blob([JSON.stringify(keys, null, 2) + '\\n'], {{ type: 'application/json' }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'exclude_keys.json';
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }});

  updateStats();
}})();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build nudity exclude_keys.json and review HTML.")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_EXCLUDE_JSON)
    parser.add_argument("--out-html", type=Path, default=DEFAULT_REVIEW_HTML)
    args = parser.parse_args()

    artworks = load_unique_artworks(args.catalog)
    excluded_keys: list[str] = []
    review_entries: list[dict] = []
    kw_counts: Counter[str] = Counter()
    allow_skip_count = 0
    ambiguous_count = 0

    for pk in sorted(artworks.keys()):
        item = artworks[pk]
        title = item.get("title") or ""
        status, matched_kw, allow_hits = classify_title(title)
        if status == "ok":
            continue

        entry = {
            "parent_key": pk,
            "title": title,
            "artist_raw": item.get("artist_raw") or "Unknown artist",
            "date_display": item.get("date_display") or "",
            "rel_path": item.get("rel_path") or "",
            "status": status,
            "keywords": matched_kw,
            "allow_hits": allow_hits,
        }
        review_entries.append(entry)

        if status == "exclude":
            excluded_keys.append(pk)
            for kw in matched_kw:
                kw_counts[kw] += 1
        elif status == "review_allow":
            allow_skip_count += 1
        elif status == "review_ambiguous":
            ambiguous_count += 1

    status_order = {"exclude": 0, "review_ambiguous": 1, "review_allow": 2}
    review_entries.sort(key=lambda e: (status_order[e["status"]], e["parent_key"]))
    excluded_keys.sort()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(excluded_keys, indent=2) + "\n", encoding="utf-8")

    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    html_text = render_review_html(
        review_entries,
        total_artworks=len(artworks),
        excluded_count=len(excluded_keys),
        ambiguous_count=ambiguous_count,
        allow_skip_count=allow_skip_count,
    )
    args.out_html.write_text(html_text, encoding="utf-8")

    print(f"Total unique artworks: {len(artworks)}")
    print(f"Excluded (written to {args.out_json}): {len(excluded_keys)}")
    print(f"Ambiguous (unchecked in HTML, bathsheba): {ambiguous_count}")
    print(f"Allow-list skipped (unchecked in HTML): {allow_skip_count}")
    print(f"Total cards in {args.out_html}: {len(review_entries)}")
    print("Keyword counts (excluded only):")
    for kw, count in kw_counts.most_common():
        print(f"  {kw}: {count}")
    print("Sample excluded titles:")
    shown = 0
    for entry in review_entries:
        if entry["status"] != "exclude":
            continue
        print(f"  {entry['parent_key']} | {entry['title']} [{', '.join(entry['keywords'])}]")
        shown += 1
        if shown >= 5:
            break


if __name__ == "__main__":
    main()
