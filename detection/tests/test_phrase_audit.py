import pytest

from detection.phrase_audit import count_contexts


def test_identical_lead_ins_can_precede_several_classes_and_other_words():
    training = ["what the fuck".split(), "so damn".split()]
    development = ["what the fucking".split(), "what the shit".split(), "they said damn".split()]
    parts = development + ["what the heck".split(), "so far so good".split()]
    summary = count_contexts(training, development, parts)
    assert summary["probe"] == {"target": 2, "other": 1}
    assert summary["totals"]["targets"] == 3
    assert summary["preceding_words"]["2"] == {
        "available": 3,
        "also_precedes_nontarget": 2,
        "in_train_target_contexts": 2,
        "in_train_same_class": 1,
        "nontarget_after_train_contexts": 1,
    }
    assert summary["preceding_words"]["1"]["nontarget_after_train_contexts"] == 3
    assert summary["preceding_words"]["3"]["available"] == 0


def test_boundaries_and_development_contexts_do_not_enter_training():
    development = [["damn"], ["new", "shit"]]
    parts = [["what", "the"], *development, ["new", "shoes"]]
    summary = count_contexts([["what", "the", "damn"]], development, parts)
    assert summary["probe"] == {"target": 0, "other": 0}
    assert summary["totals"]["targets"] == 2
    assert summary["preceding_words"]["1"]["available"] == 1
    assert summary["preceding_words"]["1"]["also_precedes_nontarget"] == 1
    assert summary["preceding_words"]["1"]["nontarget_after_train_contexts"] == 0
    assert summary["preceding_words"]["1"]["in_train_target_contexts"] == 0


def test_incomplete_transcript_rejected():
    with pytest.raises(ValueError, match="continuations"):
        count_contexts([], [["a", "damn"]], [["a", "dam"]])
