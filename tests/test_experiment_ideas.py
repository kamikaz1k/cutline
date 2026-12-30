"""The dashboard and notebook share one ordered plan. No model or audio needed."""

import re

import pytest

from scripts.export_experiments import DASHBOARD, SOURCE, render, updated


def test_saved_dashboard_matches_the_notebook():
    notes = SOURCE.read_text()
    dashboard = DASHBOARD.read_text()
    content = render(notes)
    assert updated(dashboard, content) == dashboard
    ids = re.findall(r"^\| (E\d+) \|", notes.split("## Compact model targets")[0], re.M)
    assert ids and re.findall(r'data-idea="(E\d+)"', content) == ids
    assert content.count(' open>') == 1
    assert ".md" not in content
    assert "artifacts/" not in content


def test_preserve_titles_as_plain_text_and_leave_other_panels_alone():
    content = render(SOURCE.read_text().replace(" | [", " | [<strong> & ", 1))
    assert "&lt;strong&gt; &amp; " in content
    with pytest.raises(ValueError, match="marked experiment list"):
        updated("<main></main>", content)


def test_duplicate_ids_are_rejected():
    notes = SOURCE.read_text()
    row = next(line for line in notes.splitlines() if line.startswith("| E"))
    with pytest.raises(ValueError, match="experiment ID"):
        render(notes.replace(row, row + "\n" + row, 1))


@pytest.mark.parametrize("column", [3, 4, 5, 6])
def test_reject_changed_leader_target_or_either_alert_limit(column):
    notes = SOURCE.read_text()
    row = next(line for line in notes.splitlines() if line.startswith("| 100 ms |"))
    cells = row.split("|")
    cells[column] = f" {int(cells[column]) + 1} "
    with pytest.raises(ValueError, match="100 ms"):
        render(notes.replace(row, "|".join(cells), 1))
