"""Typeset the standalone article in both editions. No external links or HTML imports."""

import re
from html import escape
from math import ceil
from pathlib import Path


def draft():
    from .findings import article

    text = Path(__file__).with_name("article.md").read_text()
    assert text.count("@@STRESS@@") == 1
    return text.replace("@@STRESS@@", article())


def words(text):
    """The article uses inline emphasis and source links. Keep links in Markdown only."""
    text = re.sub(r"\[([^\]]+)\]\(https://[^)]+\)", r"\1", text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escape(text))


SHORT = {
    "Playback delay": "Delay",
    "On time out of 938": "On time",
    "Gained / lost": "Gain / loss",
    "Ordinary alerts": "Ordinary",
    "Soundalike alerts": "Similar",
    "Entire word hidden": "Full",
    "Entire word audible": "Uncut",
    "Ordinary / soundalike alerts": "False¹",
    "Original": "0",
    "+20 ms": "+20",
    "+40 ms": "+40",
    "+60 ms": "+60",
    "Passed all four": "All",
    "Passed some": "Some",
}


def heading(label):
    if label not in SHORT:
        return f'<th scope="col">{words(label)}</th>'
    long = words(label)
    return (
        f'<th scope="col" aria-label="{long}"><span class="long">{long}</span>'
        f'<span class="short">{SHORT[label]}</span></th>'
    )


def table(block):
    head, divider, *data = [
        [c.strip() for c in ln.strip("|").split("|")] for ln in block.splitlines()
    ]
    if len(head) != len(divider) or any(not re.fullmatch(r":?---:?", c) for c in divider):
        raise ValueError("Unexpected table separator")
    if not data or any(len(row) != len(head) for row in data):
        raise ValueError("Incomplete table")
    cols = "".join(heading(c) for c in head)
    rows = []
    for row in data:
        cells = "".join(f"<td>{words(c)}</td>" for c in row[1:])
        rows.append(f'<tr><th scope="row">{words(row[0])}</th>{cells}</tr>')
    label = words(f"Results by {head[0].lower()}. Scroll horizontally to read all columns.")
    hint = (
        '<p class="short note">¹False alerts on ordinary speech / soundalikes. Full means the entire word was hidden. Uncut means none of it was muted.</p>'
        if head[0] == "Detector"
        else ""
    )
    return (
        f'<div class="wide" tabindex="0" role="region" aria-label="{label}">'
        f"<table><thead><tr>{cols}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>{hint}"
    )


def render(text):
    """Render just the blocks present in our local draft. Escape all other markup."""
    if "@@" in text or not text.startswith("# "):
        raise ValueError("Incomplete draft")
    count = ceil(len(text.split()) / 220)
    output = [
        '<article class="shell" id="article" tabindex="-1" aria-labelledby="title">',
        (
            '<div class="topline"><a href="#top">← Back to results</a>'
            f'<span class="kicker">{count} min read</span></div>'
        ),
    ]
    for block in text.strip().split("\n\n"):
        if block.startswith("# "):
            output.append(f'<h1 id="title">{words(block[2:])}</h1>')
        elif block.startswith("## "):
            output.append(f"<h2>{words(block[3:])}</h2>")
        elif block.startswith("|"):
            output.append(table(block))
        elif block.strip():
            output.append(f"<p>{words(block)}</p>")
    output.append('<a class="return" href="#compare">Explore all three delays →</a></article>')
    return "\n".join(output)
