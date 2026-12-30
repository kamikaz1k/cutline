import numpy as np

from detection.fit import onset_rank, prefix_rank
from detection.score import measure
from detection.states import targets


def test_ages_use_no_preonset_frames():
    row = dict(times=[[160, 480]], labels=[3])
    base = targets(row, 17)
    onset = targets(row, 17, "onset")
    prefix = targets(row, 17, "prefix")
    assert all((x[:2] == 0).all() for x in (base, onset, prefix))
    for columns, expected in [
        (base, [[5, 6, 7], [8, 9, 10], [11, 12, 13]]),
        (onset, [[3, 4], [4, 5], [5, 6, 7]]),
        (prefix, [[2, 3], [3, 4], [4, 5, 6]]),
    ]:
        assert [np.flatnonzero(x).tolist() for x in columns.T] == expected
    row.update(times=[[160, 240], [240, 320]], labels=[3, 2])
    assert targets(row, 10, "prefix")[3, 0] == -100


def test_strict_100_includes_service_time():
    row = dict(id="t", labels=[1], speaker="g", times=[[80, 480]], words=["fuck"])

    def check(t, cost):
        return measure([row], {"t": [[1, t]]}, compute={"t": {t: cost}})

    assert check(60, 40)["under100"] == 0
    assert check(100, 79.999)["under100"] == 1
    assert check(100, 80.0)["under100"] == 0
    assert check(180, 0)["under100"] == 0
    assert check(260, 70.0)["by250"] == 1
    assert check(260, 70.1)["by250"] == 0
    assert prefix_rank(check(100, 1)) > prefix_rank(check(180, 1))
    assert onset_rank(check(260, 1)) > onset_rank(check(340, 1))


def test_fast_rules_match_offline_and_never_cross_boundary():
    from detection.rapid import QuickGate, QuickRule, offline_scores
    from detection.gate import sparse

    rng = np.random.default_rng(7004)
    offsets = np.array([0, 1, 24, 26, 90])
    x = rng.standard_normal((340, 3, 5), dtype=np.float32)
    for rule in (QuickRule(0.5, 0.75, 0.15), QuickRule(0.4, 1, 0), QuickRule(0.6, 1, 0, 2, 3.0)):
        sc, cls = offline_scores(x, offsets, rule)
        ref = sparse(sc, cls, offsets, rule.standard())
        for i, clip in enumerate(np.split(x, offsets[1:])):
            g = QuickGate(rule)
            assert [v for m in clip for v in g.push(m)] == ref.get(i, [])


def test_early_recovery_cooldown_applied_once():
    from detection.rapid_eval import combine

    a = {"q": [[2, 20]]}
    b = {"q": [[2, 340]]}
    c = {"q": [[4, 340], [2, 820]]}
    assert combine(a, b, c) == {"q": [[2, 20], [4, 340], [2, 820]]}


def test_delay_opportunity_counts_whole_partial_and_missed():
    from detection.budgets import opportunity

    r = dict(
        id="c",
        speaker="g",
        labels=[1, 2, 3],
        times=[[0, 200], [300, 600], [600, 700]],
        words=["a", "b", "c"],
    )
    hit = opportunity([r], {"c": [[1, 20], [2, 500]]}, {"c": {20: 79.5, 500: 50}})
    assert hit["under100"] == 1
    assert hit["cuts"]["99"]["full"] == 0
    assert hit["cuts"]["99"]["part"] == 2
    assert hit["cuts"]["99"]["none"] == 1
    assert hit["cuts"]["250"]["full"] == 2
    assert hit["cuts"]["250"]["remaining_fraction"] == 1 - 100 / 600
    assert hit["cuts"]["1000"]["none"] == 1
