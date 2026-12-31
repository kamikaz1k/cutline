"""Render the public, one-page Cutline listening guide from aggregate playback data."""
import argparse
import csv
from io import BytesIO
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/podcast-playback.csv"
DEST = ROOT / "output/pdf/cutline-listening-choices.pdf"
INK, GREEN, DIM, LINE = "#102e29", "#006750", "#465f58", "#cedbd4"
MINT, LIME, ORANGE, RUST = "#a4efd3", "#d5fb98", "#ff8658", "#a73f1e"
DETAILS = "https://github.com/kamikaz1k/cutline/blob/master/docs/PODCAST_PLAYBACK.md"
SETUP = "https://github.com/kamikaz1k/cutline/blob/master/podcasts/README.md#prepare-a-mac"


def render(rows):
    mac, phone = rows[:3], rows[3:]
    expected = [("TinyASR", "3000"), ("Nemotron", "500"), ("Nemotron", "3000"),
                ("TinyASR", "3000"), ("TinyASR", "2000"), ("Nemotron", "500")]
    assert [(r["detector"], r["lookahead_ms"]) for r in rows] == expected
    assert [(r["platform"], r["targets"], r["clean_clips"]) for r in rows] == (
        [("M1 Max", "116", "120")] * 3 + [("iPhone 17 Pro", "8", "4")] * 3)
    hits = [int(r["first_sound_allowed"]) for r in mac]
    touch = [int(r["clean_touched"]) for r in mac]
    assert hits == [105, 89, 108] and touch == [4, 9, 37], "Review the editorial claims"
    out = BytesIO()
    page = canvas.Canvas(out, pagesize=letter, invariant=True, pageCompression=1)
    page.setTitle("Cutline Pods | Choosing a podcast filter")
    page.setAuthor("Cutline research")
    page.setSubject("TinyASR and Nemotron in the Build 12 podcast player")
    page.setCreator("Cutline listening guide")

    def rect(x, y, w, h, color, radius=0):
        page.setFillColor(HexColor(color))
        page.roundRect(x, 792-y-h, w, h, radius, fill=1, stroke=0)

    def txt(x, y, s, size=11, color=INK, font="Helvetica", right=False, limit=572):
        page.setFont(font, size)
        page.setFillColor(HexColor(color))
        width = page.stringWidth(s, font, size)
        origin = x-width if right else x
        if origin < 36 or origin+width > limit+.1 or y>766:
            raise ValueError(f"Outside text bounds at {origin+width}: {s}")
        page.drawString(origin, 792-y, s)

    def title(y, label):
        txt(40, y, label, 21, INK, "Times-Bold")

    bold = "Helvetica-Bold"
    rect(0, 0, 612, 792, "#fbfaf5")
    for i, h in enumerate((7, 13, 19, 10)):
        rect(40+i*5, 43-h/2, 3, h, GREEN, 1.5)
    rect(60, 41.5, 7, 3, RUST, 1)
    txt(75, 47, "CUTLINE PODS", 11, GREEN, bold)
    txt(572, 47, "LISTENING GUIDE    /    BUILD 12", 9, DIM, bold, True)
    rect(40, 61, 532, 1, INK)
    txt(40, 106, "Choosing a podcast filter", 37, INK, "Times-Bold")
    rect(40, 128, 532, 111, INK, 9)
    txt(57, 151, "FOR RECORDED PODCASTS", 9, MINT, bold)
    txt(57, 183, "TinyASR", 27, "#ffffff", bold)
    txt(185, 183, "3 seconds  /  Bleep", 17, LIME, bold)
    txt(57, 207, "The player reads ahead in the episode to place cuts around individual words.", 11.6, "#ffffff")
    txt(57, 223, "Three seconds describes the preview. Playback can start while the scan continues.", 11.6, "#ffffff")
    title(277, "Which edits would you hear?")
    txt(572, 277, "19 MIN 17 S MIX    /    MAC M1 MAX", 9, DIM, bold, True)
    txt(40, 300, "All three settings processed the same recording. The first sound of a word could pass.", 11.3, DIM)
    for x, label in [(40,"Detector and preview"), (217,"Words covered"), (355,"Clean clips hit"), (484,"Clean audio lost")]:
        txt(x, 329, label, 10, DIM, bold)
    for i, (r, name) in enumerate(zip(mac, ["TinyASR   /   3 s", "Nemotron   /   500 ms", "Nemotron   /   3 s"])):
        y = 356 + 38*i
        if not i:
            rect(33, y-18, 546, 32, "#dff1e4", 4)
        else:
            rect(40, y+16, 532, .65, LINE)
        txt(40, y+2, name, 11.6, GREEN if not i else INK, bold if not i else "Helvetica")
        for x, count, total, color in [(217,hits[i],116,GREEN),(355,touch[i],120,RUST)]:
            rect(x, y-5, 59, 6.5, "#c5d6cc", 2)
            rect(x, y-5, 59*count/total, 6.5, color, min(2,29*count/total))
            txt(x+118, y+2, f"{count} / {total}", 10.8, color, bold, True)
        txt(563, y+2, f"{int(r['clean_cut_ms'])/1000:.2f} s", 11.5, INK, bold, True)
    txt(40, 472, "TinyASR hid 102 whole words. It covered 16 more words than the 500 ms setting when the", 11.1)
    txt(40, 488, "first sound could pass. At 3 s, Nemotron covered three more than TinyASR but cut into", 11.1)
    txt(40, 504, "33 more clean clips. Even a brief overlap counted. Both models can miss explicit words.", 11.1)
    title(544, "A separate iPhone 17 Pro check")
    txt(572, 544, "50.97 S SAMPLE", 9, DIM, bold, True)
    first = phone[0]
    assert first["whole"] == "8" and first["clean_touched"] == "0"
    txt(40, 566, f"TinyASR covered all eight words and left all four clean clips intact. It scanned the sample in {first['scan_s']} s.", 11)
    txt(40, 582, "This small local test checks playback on the phone. Results will vary across shows and speakers.", 11, DIM)
    rect(40, 605, 532, .8, LINE)
    title(636, "Try the same passage twice")
    txt(40, 659, "In Settings > Advanced, pick TinyASR at 3 s. Choose Bleep or Mute for the language filter.", 11)
    txt(40, 675, "Switch to Nemotron at 500 ms, let the queued audio play, then rewind 15 seconds to compare.", 11)
    txt(40, 697, "TinyASR requires the model pack. Only direct podcast audio is filtered. Spotify and YouTube play as is.", 10.4, DIM)
    rect(40, 722, 532, 1, INK)
    txt(40, 746, "SOURCE   /   CUTLINE PLAYER TESTS", 8.8, DIM, bold)
    for x, label, url in [(454,"FULL RESULTS",DETAILS),(572,"IPHONE SETUP",SETUP)]:
        txt(x, 746, label, 9, GREEN, bold, True)
        page.linkURL(url, (x-89, 35, x+1, 61), thickness=0)
    page.showPage()
    page.save()
    return out.getvalue()


def main(check=False):
    with SOURCE.open(encoding="utf-8") as handle:
        pdf = render(list(csv.DictReader(handle)))
    if check:
        if not DEST.exists() or DEST.read_bytes() != pdf:
            raise ValueError("Regenerate the listening brief with the same ReportLab version")
    else:
        DEST.parent.mkdir(parents=True, exist_ok=True)
        DEST.write_bytes(pdf)
    print(DEST.relative_to(ROOT))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(**vars(p.parse_args()))
