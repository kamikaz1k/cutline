from types import SimpleNamespace

import numpy as np
import pytest

from detection.prior_text import prior_words, visibility, rows_of_states


def test_word_visibility_depends_only_on_emitted_pieces():
    vocab = [" what", " th", "e", "m", " something"]
    ids = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]
    assert prior_words(ids, vocab, 19) == []
    assert prior_words(ids, vocab, 100) == ["what", "th"]
    assert prior_words(ids, vocab, 179) == ["what", "th"]
    assert prior_words(ids, vocab, 180) == ["what", "the"]
    assert prior_words(ids, vocab, 260) == ["what", "them"]
    context = ["oh", "what", "the", "damn"]
    ready = visibility(context, [[240, 480]], ids, vocab)
    assert ready["probe"] == ready["probe_ready"] == 1
    assert ready["ready_2"] == ready["last_pair_lag_0"] == 1
    assert ready["ready_3"] == 0
    earlier = visibility(context, [[240, 480]], ids, vocab, 80)
    assert earlier["probe"] == earlier["last_pair_lag_unmatched"] == 1
    assert earlier["ready_1"] == earlier["ready_2"] == earlier["probe_ready"] == 0


def test_missing_history_and_one_word_lag():
    vocab = [" damn", " can", " you"]
    tokens = ["damn", "can", "you", "see", "shit"]
    out = visibility(tokens, [[0, 300], [1600, 1920]], [(0, 0), (3, 1), (8, 2)], vocab)
    assert out["targets"] == 2
    assert out["any_text"] == out["eligible_2"] == out["last_pair_lag_1"] == 1
    assert out["ready_2"] == 0
    with pytest.raises(ValueError):
        visibility(tokens, [[0, 300]], [], vocab)


def test_feature_slice_does_not_include_other_clips_or_the_earlier_layer():
    rows = [{"times": [[0, 80]]}, {"times": []}, {"times": [[80, 160]]}]
    lengths = np.array([1, 4, 2])
    q = np.zeros((7, 2, 1024), np.int8)
    q[:, 1] = np.arange(7)[:, None] + 1
    scales = np.full((7, 2, 1), 0.5, dtype=np.float16)
    data = SimpleNamespace(rows=rows, shards=[(None, lengths, 0)], read=lambda _: (q, scales))
    ((chosen, batch, counts),) = list(rows_of_states(data))
    assert chosen == [rows[0], rows[2]]
    assert counts == [1, 2]
    assert batch[:, :, 0].tolist() == [[0.5, 0.0], [3.0, 3.5]]
