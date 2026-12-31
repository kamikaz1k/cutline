"""Check the public playback comparison without any recordings or model files."""
import csv
from pathlib import Path

import pytest

from detection.cadence import podcast


def test_checked_in_space_contains_the_current_player_comparison():
    root = Path(__file__).resolve().parents[1]
    site = (root / "output/cutline-huggingface/space/index.html").read_text(encoding="utf-8")
    panel = podcast.player_panel().strip()
    assert site.count(panel) == 1
    assert panel.count('class="podrow"') == 3
    assert all(site.count(f'href="{link}"') == 1 for link in podcast.PUBLIC_LINKS)


@pytest.mark.parametrize("row, column, bad", [
    (0, "first_sound_allowed", "103"),
    (1, "whole", "82"),
    (2, "clean_touched", "4"),
    (0, "targets", "938"),
    (3, "clean_clips", "120"),
    (3, "scan_s", "114.45"),
    (3, "lookahead_ms", "2000"),
])
def test_revisit_the_copy_if_results_or_populations_change(tmp_path, monkeypatch, row, column, bad):
    with podcast.SUMMARY.open(encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    rows[row][column] = bad
    changed = tmp_path / "changed.csv"
    with changed.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(podcast, "SUMMARY", changed)
    with pytest.raises(ValueError, match="Recheck"):
        podcast.player_panel()
