"""Small static counterpart to the phone dashboard. Values come from frozen test rows."""

import argparse
import html
import xml.etree.ElementTree as ET
from pathlib import Path

from detection.depth import DEPTHS
from detection.depth.common import read
from detection.depth.controls import TARGETS
from detection.depth.report import BUDGETS, LIMITS, REFS, main_rows, result_folder

OUT = Path("docs/depth-comparison.svg")
INK = "#123c34"
DIM = "#465f58"
GREEN = "#007653"
BROWN = "#a1391e"
FAINT = "#dde7df"


def render(data):
    rows = main_rows(data)
    assert len(rows) == 12
    maximum = max(
        1.04, max(r["stats"]["accepted"] / LIMITS[r["ms"]][0] for r in rows) + 0.02
    )
    left, step = 180, 253
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="615" viewBox="0 0 940 615" role="img" aria-labelledby="t d">',
        '<title id="t">Timely mutes and false alerts by model size</title>',
        '<desc id="d">A larger bar means more of the previous leader’s 938-word benchmark catches. A cross marks a failed alert limit. All counts are in the report tables.</desc>',
        '<rect width="940" height="615" rx="18" fill="#f9fbf7"/>',
        '<g font-family="Avenir Next, Helvetica, Arial, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, msg, size=16, weight=450, color=INK, end=False):
        align = "end" if end else "start"
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{html.escape(str(msg))}</text>'
        )

    def rect(x, y, w, h, color=FAINT, rx=0):
        parts.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="{rx}" fill="{color}"/>'
        )

    text(25, 37, "How much coverage survives compression?", 27, 650)
    text(
        25,
        64,
        "Timely mutes out of 938 words, allowing the first sound. Each bar compares with the leader at that delay.",
        17,
        440,
        DIM,
    )
    text(25, 106, "4-bit model", 17, 650)
    text(25, 134, "Earlier best", 15, 500, DIM)
    text(25, 158, "Alert limits", 15, 500, DIM)
    for j, ms in enumerate(BUDGETS):
        x = left + j * step
        lead, o, c = LIMITS[ms]
        text(x, 106, f"{ms} ms", 21, 650)
        text(x, 134, f"{REFS[ms]} · {lead}", 16, 550)
        text(x, 158, f"{o} ordinary / {c} similar", 15, 450, DIM)
    for i, n in enumerate(DEPTHS):
        yy = 181 + 91 * i
        rect(25, yy - 8, 890, 1)
        text(25, yy + 22, f"{n} layers", 19, 630)
        for j, ms in enumerate(BUDGETS):
            r = next(r for r in rows if r["ms"] == ms and r["depth"] == n)
            s = r["stats"]
            h = s["accepted"]
            lead, o, c = LIMITS[ms]
            x = left + j * step
            if j == 0:
                text(25, yy + 47, f"{r['bytes'] / 1e6:.1f} MB", 16, 450, DIM)
            color = GREEN if r["within"] else BROWN
            assert r["within"] == (s["ordinary"] <= o and s["confusable"] <= c)
            text(x, yy + 18, h, 20, 650, color)
            text(x + 215, yy + 18, f"{h - lead:+d} vs. best", 15, 500, DIM, True)
            length = 215 / maximum
            rect(x, yy + 28, 215, 10, FAINT, 4)
            rect(x, yy + 28, length * h / lead, 10, color, 4)
            rect(x + length - 1, yy + 24, 2, 18, INK)
            signature = "✓" if r["within"] else "×"
            desc = f"{signature}  {s['ordinary']} ordinary / {s['confusable']} similar"
            text(x, yy + 62, desc, 15, 540, color)
    rect(25, 536, 890, 1)
    text(25, 565, "✓  Within both limits", 16, 600, GREEN)
    text(228, 565, "×  Over at least one limit", 16, 600, BROWN)
    rect(505, 549, 2, 19, INK)
    text(517, 565, "Earlier best at this delay", 16, 550)
    text(25, 591, "95% coverage milestones", 15, 500, DIM)
    for j, ms in enumerate(BUDGETS):
        text(260 + j * 202, 591, f"{ms} ms · {TARGETS[ms]} words", 15, 500, DIM)
    parts.extend(["</g>", "</svg>"])
    value = "\n".join(parts) + "\n"
    ET.fromstring(value)
    return value


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    doc = render(read(result_folder(4) / "summary.json"))
    if args.check:
        assert OUT.read_text() == doc
    else:
        OUT.write_text(doc)
    print(OUT, len(doc), "bytes")
