"""Display measured continuous results and the offset study beside the primary replay."""

from .artifacts import LOCK, locked
from .history import previous_audio
from .paths import BUDGETS, OUT, ROOT, digest, read

STREAM = ROOT / "continuous/test-scores.json"
PHASES = OUT / "shifted.json"


def fixed():
    locked()
    live = read(STREAM)
    supplement = read(OUT / "continuity.json")
    assert live["lock"] == digest(LOCK) and supplement["source"] == digest(STREAM)
    old = previous_audio("test")[10]
    rows = []
    for ms in BUDGETS:
        a = old[ms]
        b = live["results"]["10"][str(ms)]["primary"]
        vals = (
            a["accepted"],
            b["accepted"],
            *[
                f"{x['unmatchedByTick']['ordinary']} / {x['unmatchedByTick']['confusable']}"
                for x in (a, b)
            ],
        )
        rows.append((ms, *vals))
    assert rows == [
        (100, 4, 14, "1 / 1", "0 / 1"),
        (250, 54, 57, "2 / 1", "3 / 1"),
        (500, 83, 73, "3 / 0", "3 / 1"),
    ]
    assert supplement["direct"]["lower"] == 59 and supplement["direct"]["upper"] == 62
    return rows, live["processing"]["step8"]


def shift_rows():
    s = read(PHASES)
    assert s["source"] == digest(OUT / "comparison.json")
    assert s["offsets"] == [0, 20, 40, 60]
    data = s["results"]["10"]
    for ms, expected in zip(BUDGETS, (156, 602, 700), strict=True):
        d = data[str(ms)]
        assert d["fast"]["alerts"][0]["accepted"] == expected
        assert sum(d["fast"]["counts"]) == 938 and d["fast"]["counts"][4] == d["fast"]["all"]
    q = data["100"]
    assert [(r["accepted"], r["ordinary"], r["confusable"]) for r in q["fast"]["alerts"]] == [
        (156, 24, 4),
        (155, 19, 6),
        (141, 25, 5),
        (150, 27, 4),
    ]
    assert [v["netPass"] for v in q["vsslow"]] == [51, 44, 30, 41]
    assert all(max(v["ordinary"], v["confusable"]) > 0 for v in q["vsslow"])
    assert [v["netPass"] for v in data["250"]["vsslow"]] == [1, -4, 22, 13]
    return data


def matched_earlybird(groups):
    """Keep the narrative paired to the archived decisions on the same audio."""
    from .bird_report import verified_pairs

    both = verified_pairs()["10"]
    old, new = both["adaptive"], both["primary"]
    assert (old["all"], new["all"]) == (21, 106)
    assert new["versus"]["within"] == 3
    for old_row, new_row, original, reference in zip(
        old["alerts"],
        new["alerts"],
        groups["100"]["fast"]["alerts"],
        [(102, 26, 9), (108, 24, 9), (86, 30, 10), (109, 22, 11)],
        strict=True,
    ):
        fields = ("accepted", "ordinary", "confusable")
        assert tuple(old_row[k] for k in fields) == reference
        assert all(new_row[k] == original[k] for k in fields)
    return old["alerts"], new["alerts"]


def stress(preview=False):
    live, cost = fixed()
    rows = "".join(
        f'<tr><th scope="row">{ms} ms</th><td>{a} → {b}</td><td>{x} → {y}</td></tr>'
        for ms, a, b, x, y in live
    )
    text = f"""
    <section class="section shell" id="stress">
      <div class="topline"><p class="kicker">The playback checks</p><span class="index">04</span></div>
      <h2>Keep the tape running.</h2>
      <div class="spread">
        <div><h3>One stream, no resets</h3>
          <p>We joined 236 excerpts and ran the model for 19 minutes of audio. Only the 100 ms setting gained words while holding down both false-alert counts.</p>
          <p>At 250 ms, the clip leader reached 54. A different older classifier, Direct, already covered 59 even with coarser cuts. The new model fell short of that result.</p>
        </div>
        <div class="counts">
          <table><caption>Clip leader → new model · 10 ms cuts</caption><thead><tr><th>Delay</th><th>On time / 116</th><th>False alerts¹</th></tr></thead>
          <tbody>{rows}</tbody></table>
          <p class="small">¹Ordinary / soundalike alerts. These are the same words as in a subset of the clip test. The estimated 99th percentile processing delay was {cost["wait"]["p99"]:.1f} ms including backlog, with a worst case of {cost["maxWait"]:.0f} ms on the Mac.</p>
        </div>
      </div>"""
    if preview:
        text += '<p class="small">The shifted recording check is running. Reload after it finishes to see that comparison here.</p>'
    else:
        groups = shift_rows()
        table = ""
        for ms in BUDGETS:
            row = groups[str(ms)]["fast"]
            cells = "".join(f"<td>{x['accepted']}</td>" for x in row["alerts"])
            table += f'<tr><th scope="row">{ms} ms</th>{cells}<td><b>{row["all"]}</b></td></tr>'
        x = groups["100"]["fast"]
        previous, current = matched_earlybird(groups)
        shifted = "".join(
            f'<tr><th scope="row">{offset} ms</th><td>{a["accepted"]} → {b["accepted"]}</td>'
            f"<td>{a['ordinary']} / {a['confusable']} → {b['ordinary']} / {b['confusable']}</td></tr>"
            for offset, a, b in zip((0, 20, 40, 60), previous, current, strict=True)
        )
        text += f"""
      <div class="spread">
        <div><h3>Move the start of the recording</h3>
          <p>Every labeled word in training and test started on an 80 ms boundary. We added a little silence before each recording and shifted the labels by the same amount. We reran the full detector and kept the thresholds fixed.</p>
          <p>At 100 ms, {x["all"]} words passed every time and {x["some"]} passed only at some offsets. The faster clock gained 30 to 51 words over its recalibrated 80 ms control at each offset, always with at least one higher false-alert count.</p>
        </div>
        <div class="counts">
          <table><caption>Leading silence · primary · 10 ms cuts</caption>
          <thead><tr><th>Delay</th><th>0 ms</th><th>+20</th><th>+40</th><th>+60</th><th>All</th></tr></thead>
          <tbody>{table}</tbody></table>
          <p class="small">Each column reuses all 938 targets. “All” counts the words passing at every offset. The earlier systems at 250 and 500 ms were scored at the original alignment only.</p>
        </div>
      </div>
      <div class="spread">
        <div><h3>Give Earlybird the same shifts</h3>
          <p>At 100 ms, 21 words passed at all four start times with Earlybird. The new detector protected 106 every time. Both false-alert counts fell in three of four comparisons.</p>
          <p>With 60 ms of leading silence the new detector still caught 41 more words. It also triggered on ordinary speech five more times. That breaks one of our two limits.</p>
        </div>
        <div class="counts">
          <table><caption>Earlybird → new · 100 ms delay</caption><thead><tr><th>Start</th><th>On time</th><th>False alerts¹</th></tr></thead>
          <tbody>{shifted}</tbody></table>
          <p class="small">¹Ordinary / soundalike. This follow-up used the existing settings. We verified all likely Earlybird alerts one stream at a time. The remaining quiet clips use batched estimates.</p>
        </div>
      </div>"""
    return text + "\n    </section>"


def article():
    _, cost = fixed()
    groups = shift_rows()
    matched_earlybird(groups)
    rows = []
    for ms in BUDGETS:
        row = groups[str(ms)]["fast"]
        cells = " | ".join(str(x["accepted"]) for x in row["alerts"])
        rows.append(f"| {ms} ms | {cells} | {row['all']} | {row['some']} |")
    table = "\n".join(rows)
    return f"""We checked our assumptions by joining 236 test excerpts into 19 minutes of continuous audio. This was a subset of the same words, with the pauses and surrounding context changed. The new system updated 58,016 times including padding. Average service was {cost["service"]["mean"]:.2f} ms for every 20 ms of audio on a Mac. The 99th percentile including the processing queue was {cost["wait"]["p99"]:.1f} ms. One backlog reached {cost["maxWait"]:.0f} ms.

Only 100 ms gave us a higher score while holding both false-alert counts down on this stream. We went from four to 14 of 116. At 250 ms, we went from 54 to 57 with one extra ordinary false alert. Direct, the other earlier classifier, had already scored 59 with coarser cuts. At 500 ms we fell from 83 to 73 with one extra soundalike alert.

We then noticed something unusually convenient about our data. Every annotated word started on an 80 ms boundary relative to its clip. The deep part of our model also ran every 80 ms.

We moved each recording by adding 20, 40 or 60 ms of silence and shifted its labels by exactly the same amount. We kept every sample of speech and reran the entire acoustic path on every recording with the settings locked. Here is what happened with 10 ms cuts.

| Delay | Original | +20 ms | +40 ms | +60 ms | Passed all four | Passed some |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

Each column describes the same 938 words. At 100 ms, 50 of the original 156 successes failed at least once when the start moved. Ordinary alerts changed from 24 to 19, 25 and 27. Soundalike alerts went from four to six, five and four.

**What if the old model was sensitive to timing too?** We returned to adaptive Earlybird at 100 ms, the one delay that had improved on both the clips and the joined audio. With the same changes to the recording, Earlybird passed 102, 108, 86 and 109 words. Only 21 words passed every time. The new model protected 106 every time.

The new detector gained 54, 47, 55 and 41 words at those four start times. Both kinds of false alert fell at the first three. At the last one, Earlybird made 22 ordinary and 11 soundalike errors. We made 27 and four. Five additional false alerts on ordinary speech broke our rule, even though the total fell.

This was an exploratory check. We kept the settings fixed. We reran 2,353 shifted clips with potential Earlybird alerts or near misses one at a time. The other quiet clips use batched scores, which can differ slightly. The historical 250 and 500 ms results apply only to the original alignment.

We could also move the recording for the new model’s recalibrated 80 ms control. At 100 ms the faster clock covered 51, 44, 30 and 41 additional words respectively. Each time, one or both kinds of false alert rose against that control. At 250 ms the lead ranged from a loss of four to a gain of 22. The extra opportunities clearly helped at the shortest delay. Their cost depends on what we compare them with."""
