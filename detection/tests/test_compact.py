import json

import numpy as np
import pytest

from detection.compact import config_for, load_settings, quantize_last
from detection.direct import digest, quantize


def test_single_quantized_state_exactly_matches_first_tap():
    rng = np.random.default_rng(113)
    frames = rng.standard_normal((64, 2, 1024)).astype(np.float16)
    frames[0] = 0
    for x in frames:
        np.testing.assert_array_equal(quantize_last(x[0]), quantize(x)[:1024])
    with pytest.raises(ValueError):
        quantize_last(frames[0])


def test_compact_excludes_vocabulary_and_decoder():
    raw = dict(
        preprocessor=dict(normalize="NA"),
        encoder=dict(n_layers=24, d_model=1024, xscaling=False, att_context_size=[[56, 0]]),
        vocabulary=["aa"],
        prompt=dict(),
        decoder=dict(),
    )
    new = config_for(raw)
    assert set(new) == {"encoder", "preprocessor"}
    assert new["encoder"]["n_layers"] == 16
    assert raw["encoder"]["n_layers"] == 24
    raw["encoder"]["att_context_size"] = [[56, 13]]
    with pytest.raises(ValueError):
        config_for(raw)


def test_compact_head_integrity(tmp_path):
    params = tmp_path / "branch-teacher.npz"
    np.savez(params, mean=np.zeros(1024))
    config = params.with_suffix(".json")
    config.write_text(
        json.dumps(dict(variant="bteach", numpy=digest(params), rule=dict(threshold=1.35)))
    )
    selection = tmp_path / "branch-selection.json"
    selection.write_text(
        json.dumps(
            dict(selected="bteach", name="branch-teacher", settings=dict(bteach=digest(config)))
        )
    )
    _, rule = load_settings(tmp_path)
    assert rule.threshold == 1.35
    np.savez(params, mean=np.ones(1024))
    with pytest.raises(ValueError, match="changed"):
        load_settings(tmp_path)
