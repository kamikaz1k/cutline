"""Refresh the private Ideas tab from the two tables in docs/RESEARCH_IDEAS.md."""

import argparse
import json
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/RESEARCH_IDEAS.md"
REFERENCE = ROOT / "podcasts/App/Resources/DetectorGuide.json"
DASHBOARD = ROOT / "scripts/nv_dashboard.html"
SNAPSHOT = ROOT / "artifacts/detection/cadence20/dashboard.html"
START = "<!-- experiment list from docs/RESEARCH_IDEAS.md -->"
END = "<!-- end experiment list -->"


def table(notes, heading, columns):
    section = notes.split(f"\n## {heading}\n", 1)
    if len(section) != 2:
        raise ValueError(f"Missing section: {heading}")
    lines = section[1].split("\n## ", 1)[0].splitlines()
    rows = []
    for line in lines:
        if not line.lstrip().startswith("|"):
            continue
        if not line.strip().endswith("|"):
            raise ValueError(f"Incomplete row in {heading}: {line}")
        rows.append([cell.strip() for cell in line.strip()[1:-1].split("|")])
    if len(rows) < 3 or rows[0] != columns.split("|"):
        raise ValueError(f"Missing or unrecognized table: {heading}")
    for row in rows[2:]:
        if len(row) != len(rows[0]) or not all(row):
            raise ValueError(f"Incomplete row in {heading}: {row}")
    return rows[2:]


def render(notes):
    reviewed = re.search(r"^Reviewed (\d{1,2} [A-Za-z]+ \d{4})\.", notes, re.MULTILINE)
    if not reviewed:
        raise ValueError("Missing review date")
    ideas = table(notes, "Experiment priorities", "ID|Stage|Experiment|Test|Decision")
    goals = table(
        notes,
        "Compact model targets",
        "Lookahead|Reference|On time|Student minimum|Ordinary max|Soundalike max",
    )
    seen = set()
    entries = []
    for code, stage, title, test, decision in ideas:
        if not re.fullmatch(r"E\d{2,}", code) or code in seen:
            raise ValueError(f"Duplicate or invalid experiment ID: {code}")
        seen.add(code)
        # Keep local evidence links in the notebook. Only the title goes to the phone.
        link = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", title)
        if not link or not (SOURCE.parent / link[2].split("#")[0]).is_file():
            raise ValueError(f"Missing evidence for {code}: {title}")
        opened = " open" if not entries else ""
        entries.append(
            f'<details class="idea" data-idea="{code}"{opened}>'
            f'<summary><span class="ideaID">{code}</span>'
            f"<span><small>{escape(stage)}</small><b>{escape(link[1])}</b></span>"
            '<i aria-hidden="true"></i></summary>'
            f'<div class="ideaBody"><p>{escape(test)}</p>'
            f"<p><strong>Decision</strong> {escape(decision)}</p></div></details>"
        )
    rows = []
    benchmark = json.loads(REFERENCE.read_text())
    for goal, result in zip(goals, benchmark["rows"], strict=True):
        ms, model, hits, minimum, ordinary, similar = goal
        # The two alert ceilings must come from the same detector as the hit count.
        winner = max(("staged", "tuned"), key=lambda k: result[k]["hits"])
        leader = result[winner]
        if (ms, model, int(hits), int(ordinary), int(similar)) != (
            f"{result['ms']} ms",
            f"{winner.title()} Nemotron",
            leader["hits"],
            leader["ordinary"],
            leader["similar"],
        ):
            raise ValueError(
                f"Reference or alert limits disagree with the benchmark at {ms}"
            )
        if int(minimum) != (int(hits) * 95 + 99) // 100:
            raise ValueError(f"Check the 95% retention target at {ms}")
        rows.append(
            f'<tr><th scope="row">{escape(ms)}<small>{escape(model)}</small></th>'
            f"<td>{int(hits)}</td><td><b>{int(minimum)}</b></td>"
            f"<td>{int(ordinary)} / {int(similar)}</td></tr>"
        )
    return f"""<div class="ideaIntro"><span>{len(entries)} ideas in priority order</span><span>Reviewed {reviewed[1]}</span></div>
<div class="ideaFocus">
 <section class="ideaLead" aria-label="First priorities">{"".join(entries[:2])}</section>
 <section class="ideaGoals" aria-labelledby="goalTitle">
  <h2 id="goalTitle">Compact model targets</h2>
  <p>Keep at least <b>95%</b> of each leader’s on-time mutes with <b>20–40 MB</b> of weights.</p>
  <table aria-label="Minimum counts for the {int(benchmark["n"])}-word replay">
   <thead><tr><th>Lookahead</th><th>Leader</th><th>Goal</th><th>Max alerts</th></tr></thead>
   <tbody>{"".join(rows)}</tbody>
  </table>
  <p class="ideaNote">Alert limits apply separately to ordinary speech (left) and soundalikes (right).</p>
  <a href="#training-run">Compare models and training runs <span aria-hidden="true">→</span></a>
 </section>
</div>
<section class="ideaRest" aria-label="Remaining experiments">{"".join(entries[2:])}</section>
<a class="ideaHistory" href="#archive">Browse completed experiments <span aria-hidden="true">→</span></a>"""


def updated(page, content):
    if (
        page.count(START) != 1
        or page.count(END) != 1
        or page.index(END) < page.index(START)
    ):
        raise ValueError("Expected one marked experiment list in the dashboard")
    return (
        page.split(START)[0] + START + "\n" + content + "\n" + END + page.split(END)[1]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Fail on stale dashboard copies"
    )
    args = parser.parse_args()
    content = render(SOURCE.read_text())
    pages = [DASHBOARD]
    if args.check and SNAPSHOT.exists():
        pages.append(SNAPSHOT)
    for path in pages:
        old = path.read_text()
        new = updated(old, content)
        if old == new:
            continue
        if args.check:
            raise SystemExit(
                f"{path.name} is stale. See README.md for refresh commands."
            )
        path.write_text(new)


if __name__ == "__main__":
    main()
