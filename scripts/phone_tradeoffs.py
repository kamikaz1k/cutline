"""One source for the podcast setting comparison in Markdown, SVG and print."""

import math
from dataclasses import dataclass
from html import escape

START = "<!-- listener priorities begin -->"
END = "<!-- listener priorities end -->"
CHART = "phone-tradeoffs.svg"
WIDTH = 1040
INK = "#12332f"
DIM = "#50645f"
GREEN = "#007759"
RUST = "#a4471c"
LINE = "#d7e2dc"
PAPER = "#ffffff"
CANDIDATES = (
    ("staged", 500, "Original Nemotron", "Catch more words"),
    ("rapid", 500, "Tuned 20 ms", "Fewer interruptions"),
    ("direct", 500, "Earlybird", "Compact research model"),
    ("staged", 250, "Original Nemotron", "Shorter preview"),
    ("rapid", 250, "Tuned 20 ms", "Shorter preview"),
    ("staged", 100, "Original Nemotron", "Timing experiment"),
    ("rapid", 100, "Tuned 20 ms", "Timing experiment"),
)


@dataclass(frozen=True)
class Result:
    method: str
    ms: int
    name: str
    label: str
    n: int
    hits: int
    full: int
    open: int
    extra: int
    hours: float

    @property
    def coverage(self):
        return 100 * self.hits / self.n

    @property
    def rate(self):
        return self.extra / self.hours


def rows(data):
    """Use app timing throughout. Keep the two listening samples separate."""
    results = []
    variants = list(CANDIDATES)
    finals = [
        "student" in data["cells"][f"{source}-{ms}-app"]
        for source in ("old", "long", "ordinary", "confusable")
        for ms in (100, 250, 500)
    ]
    if any(finals):
        if not all(finals):
            raise ValueError(
                "Finish all three compact comparisons before adding the finalists"
            )
        variants.extend(
            ("student", ms, "Earlybird E02", "Compact finalist")
            for ms in (500, 250, 100)
        )
        variants.sort(key=lambda row: -row[1])
    for method, ms, name, label in variants:
        original = data["cells"][f"old-{ms}-app"][method]
        reference = original["stats"]
        alert = data["cells"][f"long-{ms}-app"][method]["stats"]
        _, max_normal, max_similar = data["limits"][str(ms)]
        raw = original["raw"]
        passes = raw["ordinary"] <= max_normal and raw["confusable"] <= max_similar
        if passes != original["within"]:
            raise ValueError("Alert counts and locked limit decision disagree")
        if (method == "student" or (method == "staged" and ms < 500)) and not passes:
            label = "Over alert limit"
        elif not passes:
            raise ValueError(
                f"Review the shortlist. {name} at {ms} ms exceeded a locked alert limit."
            )
        r = Result(
            method,
            ms,
            name,
            label,
            reference["n"],
            reference["accepted"],
            reference["full"],
            reference["open"],
            alert["extra"],
            alert["hours"],
        )
        if not (
            r.n > 0
            and 0 <= r.full <= r.hits <= r.n - r.open <= r.n
            and 0 < r.hours < math.inf
            and r.extra >= 0
        ):
            raise ValueError(f"Invalid speech totals for {name}")
        if results and (
            r.n != results[0].n or not math.isclose(r.hours, results[0].hours)
        ):
            raise ValueError(
                "The compared models must use the same word and conversation samples"
            )
        results.append(r)
    return results


def outside(data, values):
    """Show edit duration separately from the number of unmatched alerts."""
    models = [v for v in values if v.ms == 500]
    result = [
        "| Speech at 500 ms | Hours | " + " | ".join(r.name for r in models) + " |",
        "| --- | ---: |" + " ---: |" * len(models),
    ]
    for tag, name in [
        ("long", "Conversation"),
        ("ordinary", "Ordinary speech"),
        ("confusable", "Clean soundalikes"),
    ]:
        source = data["cells"][tag + "-500-app"]
        records = [source[r.method]["stats"] for r in models]
        duration = records[0]["hours"]
        details = []
        for record in records:
            if not math.isclose(duration, record["hours"]) or duration <= 0:
                raise ValueError("Duration differs within the listening sample")
            rate = record["outsideMS"] / 1000 / duration
            if not math.isclose(rate, record["outsideSecH"]):
                raise ValueError("Check units for time muted outside targets")
            details.append(f"{record['extra']} alerts · {rate:.2f} s/h")
        result.append(f"| {name} | {duration:.2f} | " + " | ".join(details) + " |")
    return "\n".join(result)


def gaps(data, values):
    source = data["cells"]["long-500-app"]
    a, b = (source[m.method].get("unrelated") for m in values[:2])
    if a is None or b is None:
        return ""
    changes = ""
    if "unique" in a and "unique" in b:
        if a["fewer"] + b["fewer"] + b["ties"] != a["clips"]:
            raise ValueError("Paired recording counts disagree")
        changes = (
            f"\n\n**If you switched from Original to Tuned**, {a['unique']} of those gaps would play through "
            f"and {b['unique']} new ones would appear elsewhere. A gap counts as new only if no mute in the "
            f"other version overlaps it. Tuned made fewer such cuts in {b['fewer']} of {b['clips']} conversations, "
            f"Original in {a['fewer']}, with {b['ties']} ties. Those conversations include repeated speakers."
        )
    return (
        "**How many separate interruptions would play?** After combining overlapping mutes in the conversations, "
        f"Original made **{a['cuts']} cuts** entirely outside marked words ({a['durationMS'] / 1000:.2f} seconds total). "
        f"Tuned made **{b['cuts']}** ({b['durationMS'] / 1000:.2f} seconds). "
        "These are gaps in playback. Some may fall on a word the transcript missed or during a pause. "
        "The table also counts extra audio removed around a correctly muted word."
        + changes
    )


def priorities(data, values):
    a, b, *_ = values
    paired = data["paired"]["old-500-app"]["staged-rapid"]
    only_a, only_b = paired["gains"], paired["losses"]
    both = a.hits - only_a
    neither = a.n - both - only_a - only_b
    if b.hits - only_b != both or min(both, neither, only_a, only_b) < 0:
        raise ValueError("Paired wins disagree with the app totals")
    lo, hi = paired["onTimePP"]["interval"]
    alerts = data["paired"]["long-500-app"]["staged-rapid"]["extraPH"]
    low, high = alerts["interval"]
    if a.hits <= b.hits or a.extra <= b.extra:
        raise ValueError("Update the proposed choices to match the new evidence")
    title = f"At 500 ms, Original caught {a.hits - b.hits} more words in time. Tuned raised {a.extra - b.extra} fewer extra alerts."
    text = [
        "### Catch more words or have fewer interruptions?",
        (
            f"**{title}** Both choices give the player the same half-second preview. "
            "The proposed **Safe** setting would use original Nemotron. **Accurate** would use Tuned 20 ms. "
            "I’d label the buttons **Catch more words** and **Fewer interruptions**. Neither model caught everything, "
            "and fewer alerts alone cannot establish overall accuracy."
        ),
        f"![{title} The table below gives each model's results.]({CHART})",
        (
            "[Try the two priorities on the dashboard](LOCAL_DEMOS.md#dashboard) · "
            "[One-page PDF](../output/pdf/cutline-listening-choices.pdf) · "
            "[Listen to the same clips](LOCAL_DEMOS.md#blind-listening)"
        ),
        (
            f"Read the columns separately. The green bars measure on-time mutes on **{a.n:,} marked words**, "
            "allowing the opening sound. The orange bars count alerts with no matching label per hour in "
            f"**{a.hours:.2f} hours of separate conversation**. A duplicate or an unmarked word can count as an extra alert. "
            "Several alerts can produce a single audible interruption. The two samples cannot give a single accuracy score. "
            "“Over alert limit” refers to the separate historical controls for that preview. The older 24.3 MB Earlybird was only replayed on fresh speech at 500 ms."
        ),
        "| Priority | Model and preview | In time | Whole word | Untouched | Extra alerts | Per hour |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    table = text[-2:] + [
        f"| {r.label} | {r.name} · {r.ms} ms | {r.hits} ({r.coverage:.1f}%) | {r.full} | {r.open} | {r.extra} | {r.rate:.2f} |"
        for r in values
    ]
    text[-2:] = ["\n".join(table)]
    text.extend(
        [
            (
                f"**The two models miss different words.** At 500 ms, both covered {both} in time. "
                f"Only Original covered {only_a}, only Tuned covered {only_b} and neither covered {neither}. "
                f"Tuned left {b.open} words completely untouched versus {a.open} for Original. "
                "The remaining misses include edits that started late or stopped early."
            ),
            (
                f"**How much might the gap vary?** Original's advantage was {a.coverage - b.coverage:.1f} percentage points "
                f"(paired 95% interval {lo:.1f} to {hi:.1f}, {paired['groups']} speaker groups). It also raised "
                f"{a.rate - b.rate:.2f} more extra alerts per hour (paired 95% interval {low:.2f} to {high:.2f}, "
                f"only {alerts['contributing']} speaker pairs). Differences use unrounded rates."
            ),
            (
                "Both proposed modes satisfy the two original alert limits. "
                "Only the two Nemotron versions have run in this iPhone player. "
                "Tuned checks for words every 20 ms. That interval is independent of the playback preview. "
                "The two priority buttons are a design proposal. The app still exposes the models separately."
            ),
            "### How much audio disappears?",
            gaps(data, values),
            (
                "Each cell gives the number of extra alerts in that recording set and the seconds muted per hour **outside marked words**. "
                "That duration includes the edges of otherwise correct mutes. The whole sample matters. "
                "On ordinary speech the two proposed modes cut almost exactly the same amount of audio."
            ),
            outside(data, values),
        ]
    )
    return "\n\n".join(text)


def height(values):
    return 806 if len(values) == 10 else 674


def chart(values, rect, text):
    """Draw a single vector chart with the same dimensions in the report and PDF."""
    a, b, *_ = values
    cap = max(12, math.ceil(max(v.rate for v in values)))
    h = height(values)
    rect(0, 0, WIDTH, h, PAPER)
    text(32, 42, "Timely mutes and extra alerts", 30, INK, True)
    text(
        32,
        75,
        f"At 500 ms, Original caught {a.hits - b.hits} more words. Tuned raised {a.extra - b.extra} fewer extra alerts.",
        21,
        DIM,
    )
    rect(32, 99, WIDTH - 64, 1, LINE)
    for x, label, subtitle, color in [
        (32, "Detector and preview", "App timing", INK),
        (354, "Muted in time", f"Higher is better  /  {a.n:,} words", GREEN),
        (
            702,
            "Extra alerts per hour",
            f"Lower is better  /  {a.hours:.2f} h of conversation",
            RUST,
        ),
    ]:
        text(x, 134, label, 21, color, True)
        text(x, 160, subtitle, 17, DIM)
    expanded = len(values) == 10
    baselines = (
        (204, 260, 316, 372, 442, 498, 554, 624, 680, 736)
        if expanded
        else (204, 266, 328, 404, 466, 542, 604)
    )
    rect(16, 178, WIDTH - 32, 116 if expanded else 124, "#f0f7f3", 12)
    for i, (r, y) in enumerate(zip(values, baselines, strict=True)):
        if i and values[i - 1].ms != r.ms:
            rect(32, y - 32, WIDTH - 64, 1, LINE)
        text(32, y, r.name, 21, INK, True)
        text(314, y, f"{r.ms} ms", 19, INK, False, "end")
        text(32, y + 24, r.label, 17, RUST if r.label == "Over alert limit" else DIM)
        for x, ratio, value, sub, color, background in [
            (
                354,
                r.hits / r.n,
                f"{r.coverage:.1f}%",
                f"{r.hits} of {r.n:,} words",
                GREEN,
                "#d8e9e1",
            ),
            (
                702,
                r.rate / cap,
                f"{r.rate:.2f}",
                f"{r.extra} extra alerts",
                RUST,
                "#f3e3d6",
            ),
        ]:
            rect(x, y - 14, 217, 15, background, 4)
            rect(x, y - 14, 217 * ratio, 15, color, 4)
            text(x + 303, y + 1, value, 21, color, True, "end")
            text(x, y + 24, sub, 17, DIM)
    rect(32, h - 33, WIDTH - 64, 1, LINE)
    text(
        32,
        h - 7,
        f"Scales run from 0 to 100% and 0 to {cap} alerts per hour. Extra alerts can include duplicates or missing labels.",
        17,
        DIM,
    )


def svg(values):
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height(values)}" viewBox="0 0 {WIDTH} {height(values)}" role="img" aria-labelledby="title description">',
        '<title id="title">Podcast filtering by model and preview</title>',
        '<desc id="description">'
        + escape(
            " ".join(
                f"{r.name}, {r.ms} ms, {r.label}. {r.hits} of {r.n} muted in time, {r.rate:.2f} extra alerts per hour in separate conversations."
                for r in values
            )
        )
        + "</desc>",
        '<g font-family="Arial, Helvetica, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def rect(x, y, w, h, color, radius=0):
        lines.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{radius}" fill="{color}"/>'
        )

    def text(x, y, s, size, color, bold=False, align="start"):
        weight = 700 if bold else 400
        lines.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{escape(s)}</text>'
        )

    chart(values, rect, text)
    return "\n".join(lines + ["</g>", "</svg>", ""])


def update(doc, data, contents, check):
    if contents.count(START) != 1 or contents.count(END) != 1:
        raise ValueError("Missing listener priorities section")
    values = rows(data)
    target = doc.with_name(CHART)
    graphic = svg(values)
    if not target.exists() or graphic != target.read_text():
        if check:
            raise ValueError(f"Regenerate {CHART}")
        target.write_text(graphic)
    first, rest = contents.split(START)
    last = rest.split(END)[1]
    return first + START + "\n" + priorities(data, values) + "\n" + END + last
