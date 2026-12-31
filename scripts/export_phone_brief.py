"""Export the one-page print companion to docs/PHONE_VALIDATION.md."""

import argparse
import json
from io import BytesIO
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from scripts import listening_burden
from scripts import phone_tradeoffs as chart

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/detection/student/phone.json"
DEST = ROOT / "output/pdf/cutline-listening-choices.pdf"


def render(data):
    rows = chart.rows(data)
    chart.priorities(data, rows)
    a, b, c = rows[:3]
    d, e = (r for r in rows if r.method == "rapid" and r.ms < 500)
    pair = data["paired"]["old-500-app"]["staged-rapid"]
    output = BytesIO()
    page = canvas.Canvas(output, pagesize=letter, invariant=True, pageCompression=1)
    page.setTitle("Cutline Pods | Choosing a listening mode")
    page.setAuthor("Cutline research")
    page.setSubject("Original Nemotron, Tuned and Earlybird at three preview lengths")
    page.setCreator("Cutline validation report")
    scale = letter[0] / 1110
    page.scale(scale, scale)
    height = letter[1] / scale
    y0 = 0

    def rect(x, y, w, h, color, radius=0):
        page.setFillColor(HexColor(color))
        page.roundRect(x, height - y0 - y - h, w, h, radius, stroke=0, fill=1)

    def text(x, y, s, size, color=chart.INK, bold=False, align="start"):
        style = "Helvetica-Bold" if bold else "Helvetica"
        page.setFillColor(HexColor(color))
        page.setFont(style, size)
        width = page.stringWidth(s, style, size)
        start = x - width if align == "end" else x
        if start < 0 or start + width > chart.WIDTH or y0 + y > height:
            raise ValueError(f"Off page: {s}")
        page.drawString(start, height - y0 - y, s)

    page.translate(35, 0)
    ink, dim, green = chart.INK, chart.DIM, chart.GREEN
    rect(32, 49, 26, 6, green, 2)
    text(70, 60, "CUTLINE  /  PODCAST PLAYBACK", 17, ink, True)
    text(1008, 60, "IPHONE 17 PRO     /     29 DEC 2026", 16, dim, True, "end")
    text(32, 124, "Choosing a listening mode", 49, ink, True)
    text(
        32,
        162,
        "Keep a 500 ms preview for podcasts. Choose which mistake bothers you more.",
        23,
        dim,
    )
    rect(32, 194, 976, 178, ink, 14)
    rect(509, 217, 1, 130, "#476560")
    for x, label, choice, line1, line2 in (
        (
            59,
            "SAFE   /   ORIGINAL NEMOTRON",
            "Catch more words",
            f"{a.hits} of {a.n} muted in time. {a.open} left untouched.",
            "Start here for coverage and scan speed.",
        ),
        (
            539,
            "ACCURATE   /   TUNED 20 MS",
            "Fewer interruptions",
            f"{b.extra} extra alerts in {b.hours:.2f} hours versus {a.extra} for Original.",
            f"The tradeoff is {b.open} words left untouched.",
        ),
    ):
        text(x, 233, label, 16, "#c8f787", True)
        text(x, 274, choice, 30, "#ffffff", True)
        text(x, 310, line1, 20, "#e0eded")
        text(x, 338, line2, 20, "#e0eded")
    text(
        32,
        404,
        "Both detectors are in the app. These labels are proposals. Fewer alerts alone cannot establish overall accuracy.",
        18,
        dim,
    )
    y0 = 418
    chart.chart(rows, rect, text)
    y0 = 0
    if len(rows) == 10:
        first, second = (
            data["cells"]["long-500-app"][r.method]["unrelated"] for r in (a, b)
        )
        text(
            32,
            1253,
            f"The first sound can pass. At 500 ms, Original alone caught {pair['gains']} words and Tuned alone caught {pair['losses']}.",
            20,
        )
        text(
            32,
            1281,
            f"Cuts outside marked words fell from {first['cuts']} to {second['cuts']}. Switching to Tuned avoided {first['unique']} gaps and added {second['unique']} elsewhere.",
            20,
        )
        text(
            32,
            1309,
            "“Over alert limit” uses separate tests of ordinary speech and soundalikes. Neither Earlybird ran on the phone.",
            20,
        )
    else:
        text(32, 1126, "What the numbers mean", 27, ink, True)
        text(
            32,
            1156,
            f"The opening sound can pass. Both models caught {a.hits - pair['gains']} words in time, Original alone caught {pair['gains']},",
            20,
        )
        text(
            32,
            1183,
            f"and Tuned alone caught {pair['losses']}. Alert counts come from separate conversations with four speaker pairs.",
            20,
        )
        text(
            32,
            1210,
            "Several alerts can produce one audible interruption. The difference may be smaller on another show.",
            20,
        )
        text(32, 1249, "Why keep the longer preview?", 23, ink, True)
        text(
            32,
            1282,
            f"At 250 ms, Tuned caught {b.hits - d.hits} fewer words than at 500 ms. At 100 ms it missed {e.n - e.hits} deadlines. Earlybird",
            20,
        )
        text(
            32,
            1309,
            f"is compact at 24.3 MB. At 500 ms, Tuned caught {b.hits - c.hits} more words and raised {c.extra - b.extra} fewer extra alerts.",
            20,
        )
    rect(32, 1340, 976, 1, chart.LINE)
    text(
        32,
        1376,
        "Source   /   Cutline phone validation, app timing and both original alert limits",
        17,
        dim,
    )
    text(1008, 1376, "READ REPORT", 17, green, True, "end")
    page.linkURL(
        "https://github.com/kamikaz1k/cutline/blob/master/docs/PHONE_VALIDATION.md",
        (831, height - 1388, 1008, height - 1355),
        relative=1,
        thickness=0,
    )
    page.showPage()
    page.save()
    return output.getvalue()


def main(check=False):
    data = json.loads(SOURCE.read_text())
    listening_burden.attach(SOURCE.parent, data)
    pdf = render(data)
    if check:
        if not DEST.exists() or DEST.read_bytes() != pdf:
            raise ValueError(
                "Regenerate the listening brief with the same ReportLab version"
            )
    else:
        DEST.parent.mkdir(parents=True, exist_ok=True)
        DEST.write_bytes(pdf)
    print(DEST.relative_to(ROOT))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(**vars(p.parse_args()))
