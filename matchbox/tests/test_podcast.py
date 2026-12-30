"""Synthetic unit tests for the podcast importer. No large assets needed here."""

import io
import json
from types import SimpleNamespace as Obj
import wave

import pytest

from matchbox.data import records
from scripts.nv_assets import components
from scripts.nv_dataset import assert_disjoint, disposition
from scripts.nv_label import align_targets, parakeet_marks, grouped
from scripts.nv_select import ENTRY, classify, inspect_wave
from matchbox.vocabulary import words


def test_component_linkage():
    x, y, z, w = [f"MSP-PODCAST_{i:04d}" for i in range(4)]
    index = components(
        {"ab": {y: [], z: []}, "bc": {x: [], y: [], "age": 2}, "d": {w: []}}
    )
    assert index == {x: x, y: x, z: x, w: w}
    row = dict(speaker=x, recording=x, split="train", sha256="0", group_known=True)
    other = dict(speaker=w, recording=w, split="test", sha256="1", group_known=True)
    assert_disjoint([row, other])
    for key in ("sha256", "recording", "speaker"):
        with pytest.raises(ValueError, match=key):
            assert_disjoint([row, other | {key: row[key]}])
    with pytest.raises(ValueError, match="Unmapped"):
        assert_disjoint([row, other | {"group_known": False}])


def test_shared_audio_connects_entire_groups_before_filtering():
    from scripts.nv_dataset import audio_links

    def clip(split, group, sha256):
        return dict(split=split, group=group, sha256=sha256)

    rows = [
        clip("train", "a", "shared"),
        clip("dev", "b", "shared"),
        clip("dev", "b", "other"),
        clip("dev", "c", "other"),
        clip("test", "d", "same"),
        clip("test", "e", "same"),
        clip("dev", "f", "independent"),
    ]
    groups, excluded = audio_links(rows)
    assert groups["a"] == groups["b"] == groups["c"]
    assert groups["d"] == groups["e"] != groups["f"]
    assert excluded == {"b", "c"}
    with pytest.raises(ValueError, match="test overlap"):
        audio_links(rows + [clip("test", "e", "other")])


def test_source_members():
    valid = "part_3/MSP-PODCAST_3141/MSP-PODCAST_3141_27.wav"
    assert ENTRY.fullmatch(valid)
    assert not ENTRY.fullmatch("../" + valid)
    assert not ENTRY.fullmatch(valid.replace("3141_27", "3140_27"))
    data = io.BytesIO()
    with wave.open(data, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        w.writeframes(bytes(16000))
    a = inspect_wave(data.getvalue(), 0.5)
    b = inspect_wave(data.getvalue(), 0.6)
    assert a["sha256"] == b["sha256"] and a["duration_ok"] and not b["duration_ok"]


def test_controls():
    for text, expected in (
        ("A fork on the beach", "confusable"),
        ("A fine house", "ordinary"),
        ("No more FUCKING delays", "target"),
        ("damned if I do", None),
        ("He said sh*t", None),
        ("I hear a bleep", None),
    ):
        assert classify(text, words(text)) == expected


def test_alignment_and_subword_matching():
    r = dict(text="the sheet is shit", seconds=2.0, kind="target", split="train")
    toks = [
        Obj(text=v, start=i * 0.2, duration=0.2)
        for i, v in enumerate([" The", " sheet", " is", " sh", "it", "."])
    ]
    assert parakeet_marks(Obj(sentences=[Obj(tokens=toks)])) == [
        dict(word="shit", start=0.6, end=1.0)
    ]
    item = Obj(text="shit", start_time=1.2, end_time=2.04)
    result = Obj(items=[item])
    assert align_targets(result, r) == ([dict(word="shit", start=1.2, end=2.0)], None)
    item.end_time = 1.2
    assert align_targets(result, r) == ([], "length")
    assert align_targets(Obj(items=[]), r) == ([], "sequence")
    label = dict(asr=["sheet"], alignment_error=None)
    assert disposition(r, label) == "unconfirmed_training"
    assert disposition(r | {"split": "test"}, label) == "accepted"
    assert (
        disposition(r | {"kind": "ordinary"}, dict(asr=[], related=True, nwords=2))
        == "disputed_control"
    )


def test_batches_and_index(tmp_path):
    rows = [
        dict(seconds=n, split="train", audio=f"{i}.wav")
        for i, n in enumerate([0.2, 0.3, 0.1, 0.1, 0.2, 0.2, 0.1])
    ]
    batches = list(grouped(rows, 2))
    assert all(len({r["seconds"] for r in b}) == 1 and len(b) <= 2 for b in batches)
    assert sum(map(len, batches)) == len(rows)
    folder = tmp_path / "train"
    folder.mkdir()
    (folder / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [r["path"] for r in records(tmp_path, "train")] == [
        folder / r["audio"] for r in rows
    ]
    (folder / "stray.json").write_text("{}")
    with pytest.raises(ValueError, match="Mixed"):
        list(records(tmp_path, "train"))


def test_focused_crops_preserve_a_target_and_half_cache_is_promoted():
    import torch
    from matchbox.model import SPAN
    from matchbox.train import crop_start, batch

    n = 1200
    for index in (0, 1, 98, 400, 1100, 1199):
        y = torch.zeros(n, dtype=torch.long)
        y[index] = 2
        for _ in range(20):
            first = crop_start(y, 256, 1.0)
            assert 0 <= first <= n - 256 and first <= index < first + 256
    samples = [(torch.zeros(64, n + SPAN - 1, dtype=torch.float16), y)]
    features, labels, aux = batch(samples, [0], 256, True, 1.0)
    assert features.dtype == torch.float32
    assert labels.max() == 2 and aux.max() == -100


def test_sustained_score_filter_never_skips_a_real_event():
    import numpy as np
    from matchbox.podcast_select import GRID, upper_bounds
    from matchbox.evaluate import detect

    rng = np.random.default_rng(404)
    for length in (1, 4, 8, 17, 60, 177):
        p = rng.dirichlet([0.5] * 6, size=length).astype(np.float32)
        for start in (0, length // 2, max(0, length - 16)):
            p[start : start + 16] = [0, 0, 0, 1, 0, 0]
            bounds = upper_bounds(p)
            for policy in GRID:
                if detect(p, 24, policy):
                    assert bounds[policy.hits] >= policy.threshold


def test_progress_snapshots_and_field_allowlist(tmp_path):
    from matchbox.progress import Progress
    from scripts.nv_dashboard import restricted_telemetry, allowed

    args = Obj(progress=tmp_path / "example.json", batch=4, epochs=2, right=24)
    p = Progress(args)
    p.setup(10, 5)
    p.step(1, False, 1, 0.25, 0.22, 0.001)
    row = json.loads(args.progress.read_text())
    assert (row["phase"], row["completed_steps"], row["total_steps"]) == ("dev", 4, 10)
    row["secret"] = "never retain"
    assert "secret" not in restricted_telemetry(row)
    p.finish()
    assert json.loads(args.progress.read_text())["completed_steps"] == 10
    assert allowed("127.0.0.1") and allowed("100.64.0.12")
    assert not any(
        map(allowed, ["0.0.0.0", "192.168.1.1", "100.33.0.1", "100.129.11.11"])
    )


def test_live_counter_accepts_only_complete_records(tmp_path):
    from scripts.nv_dashboard import CounterStream

    f = tmp_path / "stream.jsonl"
    counter = CounterStream()
    one = json.dumps(dict(key="sample", asr=["shit"], events=[{}]))
    f.write_text(one + '\n{"key":')
    expected = {"sample": ["shit"]}
    assert counter.read(f, expected)["agreement"] == 1
    with f.open("a") as out:
        out.write('"clean"}\n')
    assert counter.read(f, expected) == dict(
        checked=2, targets=1, timed=1, agreement=1, controls=1
    )
    assert counter.read(f, expected)["checked"] == 2


def test_podcast_groups_masked_words_and_near_miss_separation(tmp_path):
    from matchbox.stream import Event, Policy
    from matchbox.podcast_eval import analyze, compare, display

    policy = Policy(0.9, 3, 170, 160, 10)

    def row(k, word=None):
        return dict(
            kind="target" if word else "ordinary",
            events=[dict(word=word, start=0.12, end=0.3)] if word else [],
            seconds=1.0,
            agreement=True,
            paired=True,
            speaker="c" + str(k % 3),
            path=tmp_path / f"s{k}.wav",
        )

    hit = Event(2, 15, 440, 0.98, 29)
    items = [
        (row(1, "shit"), [hit]),
        (row(2, "damn"), []),
        (row(3), []),
        (row(4), [hit]),
        (row(5) | {"kind": "confusable"}, [hit]),
    ]
    result, _, g, t = analyze(items, policy, {})
    assert result["targets"] == 2 and result["matched"] == 1
    assert result["delays"][500]["matched_full"] == 1
    assert result["delays"][500]["false_masks"] == 1
    assert result["near_miss_controls"]["false"] == 1
    visible = display(result, result)
    assert visible["full_250"] <= visible["full_500"] <= visible["full_750"]
    assert visible["quiet_full"] == visible["full"] == 1
    assert visible["quiet_false"] == visible["false_500"]
    assert not ({"per_word", "events", "clip", "speaker"} & visible.keys())
    with pytest.raises(ValueError, match="same test set"):
        display(result, result | {"targets": 1000})
    assert result["subsets"]["disputed"]["targets"] == 0
    paired = compare((g, t), (g, t))
    assert paired["gained"] == paired["lost"] == 0
    assert paired["intervals"]["full_percent"]["difference"] == [0.0, 0.0]


def test_selection_applies_both_pools():
    from matchbox.podcast_select import choose
    from dataclasses import asdict
    from matchbox.stream import Policy

    def choice(name, score, ceiling, t):
        return dict(
            model=name,
            score=score,
            right=24,
            false_per_hour=ceiling,
            policy=asdict(Policy(t, 5)),
            sets={k: dict(false=0) for k in ("podcast", "interviews", "libri")},
        )

    rows = [
        choice("bad", 0.95, 6.1, 0.75),
        choice("new", 0.85, 4, 0.9),
        choice("new", 0.65, 0.5, 0.995),
        choice("bad", 0.75, 0.5, 0.995),
    ]
    result = choose(rows)
    assert result["preview"] == rows[1] and result["quiet"] == rows[2]


def test_bounded_archive_requires_full_digest(tmp_path, monkeypatch):
    import hashlib
    import tarfile
    from scripts import nv_transfer as tr, nv_select as selector

    raw = io.BytesIO()
    with wave.open(raw, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        f.writeframes(bytes(32000))
    doc = "MSP-PODCAST_0001"
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as t:
        info = tarfile.TarInfo(f"part_0/{doc}/{doc}_1.wav")
        info.size = len(raw.getvalue())
        t.addfile(info, io.BytesIO(raw.getvalue()))
    payload = data.getvalue()
    specs = [(len(payload), "invalid")]
    for obj in (tr, selector):
        monkeypatch.setattr(obj, "BASE", tmp_path)
        monkeypatch.setattr(obj, "PARTS", specs)
    monkeypatch.delenv("CUTLINE_NV_ARCHIVES", raising=False)
    monkeypatch.setattr(selector, "PLAN", tmp_path / "selection.json")
    row = dict(doc=doc, part=1, duration=1.0)
    selector.PLAN.write_text(json.dumps({"rows": [row]}))
    monkeypatch.setattr(tr, "CHUNK", 21)

    def mock_request(index, item):
        path, a, b = item
        path.write_bytes(payload[a:b])
        return b - a

    monkeypatch.setattr(tr, "request", mock_request)
    with pytest.raises(ValueError, match="Checksum"):
        selector.import_part(0, rolling=True)
    assert not selector.part_file(0).exists()
    assert not selector.path_for(row).exists()
    specs[0] = (len(payload), hashlib.sha256(payload).hexdigest())
    selector.import_part(0, rolling=True)
    assert selector.path_for(row).read_bytes() == raw.getvalue()
    tr.verify(0)
    assert b"".join(p.read_bytes() for p, _, _ in tr.slices(0)) == payload
    # Re-importing a prepared part must not make any network requests.
    monkeypatch.setattr(tr, "request", lambda *a: pytest.fail("Unexpected download"))
    selector.import_part(0, rolling=True)
    assert not list(tmp_path.glob("stream-*")) and not list(tmp_path.glob("verify-*"))


def test_audio_replay_honors_block_offsets():
    import numpy as np
    from collections import Counter
    from scripts.nv_listen import join, score

    clips = [np.arange(7511), np.arange(3400), np.arange(130)]
    stream, spans = join(clips)
    for x, (a, b) in zip(clips, spans):
        assert a % 320 == 0 and np.array_equal(stream[a:b], x)
    out = score(Counter({1: 2, 4: 1}), Counter({1: 3}), Counter({1: 1, 2: 1}))
    assert out["recognized_before"] == 2 and out["still_recognized"] == 1
    assert out["new_target_predictions"] == 1


def test_feature_cache_matches_ram_for_full_and_partial_crops(tmp_path):
    import torch
    import random
    from matchbox.features import FeatureCache
    from matchbox.train import batch
    from matchbox.model import SPAN

    cache = FeatureCache(tmp_path)
    orig = []
    saved = []
    for n in (27, 511, 900):
        x = torch.randn(64, n + SPAN - 1).half()
        y = torch.zeros(n, dtype=torch.long)
        y[n // 2] = 2
        orig.append((x, y))
        saved.append((cache.add(x), y.to(torch.int8)))
    for training in (False, True):
        random.seed(313)
        torch.manual_seed(116)
        expected = batch(orig, [2, 0, 1], 256, training, 1.0)
        random.seed(313)
        torch.manual_seed(116)
        result = batch(saved, [2, 0, 1], 256, training, 1.0)
        for a, b in zip(expected, result):
            assert torch.equal(a, b) and a.dtype == b.dtype
    cache.close()
    assert not any(tmp_path.iterdir())


def test_pinned_training_files_restore_offline(tmp_path, monkeypatch):
    from scripts import nv_cache as cache

    monkeypatch.chdir(tmp_path)
    original = cache.BASE / "raw/synthetic.wav"
    original.parent.mkdir(parents=True)
    original.write_bytes(b"fake input")
    monkeypatch.setattr(cache, "wanted", lambda group: [original])
    cache.pin("podcasts")
    copied = cache.location(original)
    assert not copied.samefile(original)
    original.write_bytes(b"modified")
    cache.check("podcasts", "cached")
    with pytest.raises(ValueError, match="working file"):
        cache.check("podcasts", "restore")
    assert copied.read_bytes() == b"fake input" and original.read_bytes() == b"modified"
    original.unlink()
    cache.check("podcasts", "restore")
    assert original.read_bytes() == copied.read_bytes()
    cache.check("podcasts", "verify")
    copied.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Cache mismatch"):
        cache.check("podcasts", "verify")
    with pytest.raises(ValueError, match="Disallowed"):
        cache.location(cache.ROOT / "../escape")
    cache.index("podcasts").write_bytes(b"")
    with pytest.raises(ValueError, match="manifest"):
        cache.read_index("podcasts")


def test_range_cache_refuses_to_delete_previous_downloads(tmp_path, monkeypatch):
    from scripts import nv_transfer as tr

    monkeypatch.setenv("CUTLINE_NV_ARCHIVES", str(tmp_path))
    monkeypatch.setattr(tr, "PARTS", [(40, "none")])
    monkeypatch.setattr(tr, "CHUNK", 20)
    first = tr.slices(0)[0][0]
    first.write_bytes(b"*" * 20)
    monkeypatch.setattr(tr.shutil, "disk_usage", lambda _: Obj(free=0))
    with pytest.raises(RuntimeError, match="Insufficient space"):
        tr.download(0)
    assert first.read_bytes() == b"*" * 20


def test_live_progress_preserves_simultaneous_sections(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from matchbox import podcast_report as report

    monkeypatch.setattr(report, "DASHBOARD", tmp_path / "metrics.json")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: report.live(**{str(i): {"done": i}}), range(16)))
    assert json.loads(report.DASHBOARD.read_text()) == {
        str(i): {"done": i} for i in range(16)
    }
    assert not list(tmp_path.glob("*.pending"))


def test_native_joint_counts_distinguish_losses_from_gains(tmp_path):
    from scripts.verify_speech import score
    from matchbox.vocabulary import LABEL

    label = LABEL["shit"]
    row = dict(
        path=tmp_path / "clip.wav",
        events=[
            dict(word="shit", start=0.1, end=0.3),
            dict(word="shit", start=0.5, end=0.7),
        ],
    )
    refs = {
        "clip": dict(
            targets=[[100, 300, label], [500, 700, label]],
            matched=[0],
            leak_ms=[0, 200],
            masks_ms=[[0, 400]],
        )
    }
    native = dict(
        durationMS=1000,
        blocks=50,
        elapsedMS=10,
        overReserve=0,
        events=[dict(label=label, frame=55, endFrame=66, seenMS=900, score=1.0)],
        masks=[dict(startMS=400, endMS=810)],
    )
    result = score(row, native, refs)
    assert result["matched_full"] == result["full_lost"] == result["full_gained"] == 1
    assert not refs and result["changed_masks"] == 1
    clean = score(row | {"events": []}, native | {"events": [], "masks": []}, {})
    assert clean["identical_masks"] == 1


def test_buffer_bound_preserves_identity_and_splits_misses(tmp_path):
    from dataclasses import asdict

    import pytest

    from matchbox.evaluate import metrics
    from matchbox.podcast_diagnostics import checked
    from matchbox.stream import Event, Policy

    def item(i, events, target=True):
        row = dict(
            path=tmp_path / f"item-{i}.wav",
            seconds=1.0,
            events=[dict(start=0.100, end=0.400, word="shit")] if target else [],
        )
        return row, events

    good = Event(2, 15, 460, 0.99, 29)
    late = Event(2, 20, 640, 0.99, 32)
    short = Event(2, 12, 430, 0.99, 18)
    wrong = Event(1, 15, 460, 0.99, 29)
    test = [
        item(0, [good]),
        item(1, [late]),
        item(2, [short]),
        item(3, []),
        item(4, [wrong]),
        item(5, [good], False),
        # Another class can obscure the end of an otherwise short mask.
        item(6, [short, Event(3, 29, 580, 0.98, 35)]),
    ]
    cases = []
    policy = Policy(0.95, 3, 170, 160, 10)
    result = metrics(test, policy, delays=[500, 750], cases=cases)
    result["delays"] = {str(k): v for k, v in result["delays"].items()}
    result["policy"] = asdict(policy)
    row = checked(cases, result)
    assert row["targets"] == 6
    assert row["matched_full"] == 2 and row["matched_full_no_deadline"] == 3
    assert row["deadline_only"] == row["boundary_gap"] == 1
    assert row["unmatched"] == 2 and row["unmatched_but_masked"] == 1
    assert row["audio_complete"] == 3 and row["audio_untouched"] == 1
    assert row["audio_partial"] == 2 and row["clips_with_targets"] == 6
    assert row["clips_all_audio_covered"] == 3 and row["clips_all_matched_full"] == 2
    assert row["leaked_ms"] == 410 and row["leaked_ms_no_deadline"] == 360
    assert row["false_masks"] == 1 and row["false_ms"] == 450
    cases[1]["leak_ms"][0] = 0
    with pytest.raises(ValueError, match="mask"):
        checked(cases, result)


def test_development_progress_and_cache_return_the_same_scores(tmp_path, monkeypatch):
    import numpy as np

    from matchbox import selection

    source = tmp_path / "stub.bin"
    source.write_bytes(b"input")
    rows = [{"path": source, "number": i} for i in range(207)]
    seen = []

    def generate(examples, *_):
        for r in examples:
            yield r, np.full((r["number"] % 4 + 1, 6), r["number"], dtype=np.float32)

    monkeypatch.setattr(selection, "scores", generate)
    args = (rows, tmp_path / "dev.npz", source, None, None, 24)
    original = selection.development_predictions(*args, progress=seen.append)
    assert seen == [100, 200, 207]
    seen.clear()
    monkeypatch.setattr(
        selection, "scores", lambda *_: pytest.fail("Expected a cache hit")
    )
    cached = selection.development_predictions(*args, progress=seen.append)
    assert seen == [207]
    for (a, first), (b, second) in zip(original, cached, strict=True):
        assert a == b
        np.testing.assert_array_equal(first, second)


def test_release_pairs_the_same_clips_and_allows_conversion_differences():
    import pytest

    from scripts.nv_release import verify_replay

    original = {
        "clips": 4,
        "targets": 3,
        "matched": 2,
        "delays": {"500": {"matched_full": 1, "false_masks": 1}},
    }
    primary = dict(
        clips=4,
        targets=3,
        paired_clips=4,
        identical_masks=3,
        changed_masks=1,
        matched=3,
        matched_full=2,
        reference_false_masks=1,
        match_gained=1,
        match_lost=0,
        full_gained=1,
        full_lost=0,
    )
    replay = dict(
        podcast={"clips": 6},
        podcast_primary=primary,
        podcast_extra_controls={"clips": 2, "targets": 0},
    )
    verify_replay(replay, original, 6)
    with pytest.raises(ValueError, match="clips"):
        verify_replay(replay, original, 5)
    with pytest.raises(ValueError, match="unpaired"):
        verify_replay(
            replay | {"podcast_primary": primary | {"paired_clips": 3}}, original, 6
        )
    with pytest.raises(ValueError, match="reference"):
        verify_replay(
            replay | {"podcast_primary": primary | {"full_lost": 1}}, original, 6
        )
