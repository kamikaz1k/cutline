"""The prerecorded player comparison. Use only the six published aggregates."""
import csv
from pathlib import Path

PLAYER = "https://github.com/kamikaz1k/cutline/blob/master/podcasts/README.md#prepare-a-mac"
REPORT = "https://github.com/kamikaz1k/cutline/blob/master/docs/PODCAST_PLAYBACK.md"
PUBLIC_LINKS = (PLAYER, REPORT)
SUMMARY = Path(__file__).resolve().parents[2] / "docs/podcast-playback.csv"


def player_panel():
    with SUMMARY.open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    mac = rows[:3]
    if [(r["detector"], int(r["lookahead_ms"]), int(r["whole"]), int(r["first_sound_allowed"]),
         int(r["clean_touched"]), int(r["clean_cut_ms"])) for r in mac] != [
             ("TinyASR", 3000, 102, 105, 4, 500),
             ("Nemotron", 500, 83, 89, 9, 3420),
             ("Nemotron", 3000, 108, 108, 37, 42960),
         ]:
        raise ValueError("Recheck the playback claims against the player output")
    if len(rows) != 6 or any(
        (r["platform"], r["duration_s"], r["targets"], r["clean_clips"]) != population
        for group, population in (
            (mac, ("M1 Max", "1157.26", "116", "120")),
            (rows[3:], ("iPhone 17 Pro", "50.97", "8", "4")),
        )
        for r in group
    ):
        raise ValueError("Recheck the separate Mac and iPhone samples")
    phone = rows[3]
    if (phone["detector"], phone["lookahead_ms"], phone["whole"], phone["clean_touched"],
            phone["scan_s"]) != ("TinyASR", "3000", "8", "0", "3.54"):
        raise ValueError("Recheck the 3 s iPhone result")
    scores = []
    for r in mac:
        name = r["detector"]
        delay = "3 s" if r["lookahead_ms"] == "3000" else "500 ms"
        allowed, full, clean = (int(r[k]) for k in ("first_sound_allowed", "whole", "clean_touched"))
        lost = int(r["clean_cut_ms"]) / 1000
        scores.append(f"""
          <div class="podrow">
            <h3>{name}<span>{delay}</span></h3>
            <div class="podval"><b class="allow">{allowed}</b><b class="full">{full}</b>
              <div class="rail" aria-hidden="true"><i class="allow" style="width:{allowed/116:.3%}"></i><i class="full" style="width:{full/116:.3%}"></i></div>
            </div>
            <div class="podval harm"><b>{clean}</b><div class="rail" aria-hidden="true"><i style="width:{clean/120:.3%}"></i></div></div>
            <small>{lost:.2f} s removed from clean clips</small>
          </div>""")
    return f"""
  <section class="shell podcast" id="podcasts" aria-labelledby="podTitle">
    <div class="podcopy">
      <p class="kicker">Cutline Pods &nbsp; / &nbsp; iPhone</p>
      <h1 id="podTitle">Bleep the word.<br><em>Keep the sentence.</em></h1>
      <p class="lede">Our pick for recorded podcasts is <strong>TinyASR with 3 seconds of lookahead</strong>. It reads ahead on the phone to find where a word starts and ends.</p>
      <p>On the same podcast mix, it covered 16 more words than our old 500 ms setting and interrupted five fewer clean clips, allowing the first sound through.</p>
      <div class="podlinks"><a href="{PLAYER}" target="_blank" rel="noopener noreferrer">Build the player ↗</a><a href="{REPORT}" target="_blank" rel="noopener noreferrer">Read the test ↗</a></div>
    </div>
    <figure class="podplot" aria-labelledby="podcaption">
      <figcaption id="podcaption">The same 19-minute mix <span>Mac M1 Max</span></figcaption>
      <fieldset>
        <legend>Count a word as covered when</legend>
        <input id="allow" name="score" type="radio" checked><label for="allow">First sound allowed</label>
        <input id="full" name="score" type="radio"><label for="full">Whole word hidden</label>
        <div class="podhead"><span>Detector</span><span>Covered<br>of 116</span><span>Clean clips hit<br>of 120</span></div>
        {''.join(scores)}
        <p class="podnote allow">At 3 s, Nemotron covered three more words than TinyASR but touched 33 more clean clips.</p>
        <p class="podnote full">Requiring the entire word drops TinyASR from 105 to 102. The audio stays the same.</p>
      </fieldset>
    </figure>
    <details class="poddetails">
      <summary>What did we measure on the iPhone?</summary>
      <p>In a separate 51-second sample, TinyASR at 3 s covered all eight marked words on an iPhone 17 Pro and touched none of four clean excerpts. The full scan took 3.54 s. The preview describes how far the player can read into the episode. It does not set a fixed wait before playback.</p>
      <p>The chart above measures actual edits in the Mac player. Even a slight overlap counts as hitting a clean clip. We reused recordings from development and checked a short English word list. Words can slip through on any show.</p>
    </details>
  </section>"""
