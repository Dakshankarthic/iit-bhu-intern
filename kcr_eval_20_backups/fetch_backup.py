import csv
import json
import os
import sys
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

STUDIO_URL = "https://kcr-gt-studio.vercel.app/api/state"
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("kcr_eval_20_backups")
PAGES_DIR = OUT_DIR / "pages"
IST = timezone(timedelta(hours=5, minutes=30))


def load_backup_token():
    tok = os.environ.get("KCR_BACKUP_TOKEN", "").strip()
    if tok:
        return tok
    local_file = Path(__file__).resolve().parent.parent / "local_data" / "vercel_gt_app" / ".backup_token.txt"
    if local_file.exists():
        return local_file.read_text(encoding="utf-8").strip()
    return ""


def sort_line_key(item):
    lid, val = item
    return (val.get("page", ""), lid)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PAGES_DIR.mkdir(parents=True, exist_ok=True)

    token = load_backup_token()
    if not token:
        raise RuntimeError("KCR_BACKUP_TOKEN is not set. Add it as a GitHub Actions secret or local .backup_token.txt.")

    req = urllib.request.Request(
        STUDIO_URL,
        headers={
            "Cache-Control": "no-cache",
            "Authorization": f"Bearer {token}",
            "User-Agent": "KCR-Backup-Bot/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    if not raw.get("ok"):
        raise RuntimeError(f"API error: {raw}")

    roster = raw.get("roster") or {}
    lines = raw.get("lines") or {}
    box_ops = raw.get("box_ops") or {}

    sorted_lines = dict(sorted(lines.items(), key=sort_line_key))
    sorted_boxes = dict(sorted(box_ops.items()))
    snapshot = {
        "storage": raw.get("storage", ""),
        "roster": dict(sorted(roster.items())),
        "lines": sorted_lines,
        "box_ops": sorted_boxes,
    }

    state_path = OUT_DIR / "live_state.json"
    new_state_txt = json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"
    changed = (not state_path.exists()) or (state_path.read_text(encoding="utf-8") != new_state_txt)
    if not changed:
        print("NO_CHANGE")
        return

    state_path.write_text(new_state_txt, encoding="utf-8")

    csv_path = OUT_DIR / "verified_lines.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "page", "line_id", "status", "last_editor_id", "last_editor_name",
            "edit_count", "updated_at", "transcription", "notes",
        ])
        for lid, v in sorted_lines.items():
            w.writerow([
                v.get("page", ""),
                lid,
                v.get("status", ""),
                v.get("last_editor_id", ""),
                v.get("last_editor_name", ""),
                v.get("edit_count", 0),
                v.get("updated_at", ""),
                v.get("transcription", ""),
                v.get("notes", ""),
            ])

    by_page = defaultdict(list)
    member_status = Counter()
    page_status = Counter()
    for lid, v in sorted_lines.items():
        pg = v.get("page", "unknown")
        by_page[pg].append((lid, v))
        ed = f"{v.get('last_editor_id', '?')} ({v.get('last_editor_name', '?')})"
        st = v.get("status", "pending")
        member_status[(ed, st)] += 1
        page_status[(pg, st)] += 1

    for old_txt in PAGES_DIR.glob("*_diplomatic_gt.txt"):
        old_txt.unlink()
    for pg, rows in sorted(by_page.items()):
        txt_lines = [v.get("transcription", "") for _, v in rows]
        (PAGES_DIR / f"{pg}_diplomatic_gt.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    total_saved = len(sorted_lines)
    total_verified = sum(1 for v in sorted_lines.values() if v.get("status") == "verified")
    total_uncertain = sum(1 for v in sorted_lines.values() if v.get("status") == "uncertain")
    total_excluded = sum(1 for v in sorted_lines.values() if v.get("status") == "excluded")

    md = [
        "# KCR-Eval-20 Live Backup Snapshot",
        "",
        f"- **Updated:** {now_ist}",
        f"- **Source:** {STUDIO_URL}",
        f"- **Storage:** {raw.get('storage', 'unknown')}",
        f"- **Total Saved Lines:** {total_saved} (`verified`: {total_verified}, `uncertain`: {total_uncertain}, `excluded`: {total_excluded})",
        "",
        "## By Team Member",
        "",
        "| Member | Verified | Uncertain | Excluded | Other |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    members = sorted({k[0] for k in member_status})
    for m in members:
        ver = member_status[(m, "verified")]
        unc = member_status[(m, "uncertain")]
        exc = member_status[(m, "excluded")]
        oth = sum(c for (mm, st), c in member_status.items() if mm == m and st not in ("verified", "uncertain", "excluded"))
        md.append(f"| {m} | {ver} | {unc} | {exc} | {oth} |")

    md += [
        "",
        "## By Page",
        "",
        "| Page | Verified | Uncertain | Excluded | Total |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for pg in sorted(by_page):
        ver = page_status[(pg, "verified")]
        unc = page_status[(pg, "uncertain")]
        exc = page_status[(pg, "excluded")]
        tot = len(by_page[pg])
        md.append(f"| `{pg}` | {ver} | {unc} | {exc} | {tot} |")

    (OUT_DIR / "SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"UPDATED total={total_saved} verified={total_verified} uncertain={total_uncertain} excluded={total_excluded}")


if __name__ == "__main__":
    main()
