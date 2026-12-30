"""Causal score combinations and event-level thresholds for the combined stream."""

import numpy as np

from ..bird_policy import combine
from .grading import adaptive

CAPS = {"matched": (20, 9), "guarded": (12, 5), "adaptive_limit": (20, 16)}


def smooth(v, off, alpha):
    if not alpha:
        return v
    result = v.copy()
    result[1:] = (1 - alpha) * v[1:] + alpha * v[:-1]
    result[off] = v[off]
    return result


def primary(m, off, rule):
    return smooth(combine(m, rule), off, rule["smoothing"])


def branches(first, second, off, ms):
    """Compute every signal before looking at any clean/control/target information."""
    rule = adaptive(ms)["rule"]
    base = primary(first, off, rule)
    if second is None:
        return base, {}
    v = second
    matched = primary(v, off, rule)
    cue = 0.50 * v[:, 8] + 0.30 * v[:, 9] + 0.20 * v[:, 11]
    broad = smooth(cue, off, 0.16)
    shape = 0.54 * matched + 0.46 * broad
    confirm = np.full_like(base, -100.0)
    confirm[1:] = 0.45 * base[:-1] + 0.55 * broad[1:]
    confirm[off] = -100.0
    return base, {"window": matched, "joint": shape, "broad": broad, "wait": confirm}


def combine_evidence(base, extra, mix):
    if mix == 0:
        return base
    if mix == 1:
        return extra
    return (1 - mix) * base + mix * extra


def reduce_scores(mat):
    labels = mat.argmax(1)
    return mat[np.arange(len(labels)), labels], labels.astype(np.int8) + 1


def select(labels, idx, owners, off):
    """720 ms same-class cooldown on the final combined stream only."""
    events = {}
    next_tick = {}
    for j, c, owner in zip(idx, labels, owners[idx], strict=True):
        i = int(owner)
        t = 20 + int(j - off[i]) * 80
        key = i, int(c)
        if next_tick.get(key, 0) <= t:
            events.setdefault(i, []).append([int(c), t])
            next_tick[key] = t + 720
    return events


def bounded(score, label, idx, owners, kind, limit, target):
    j = np.flatnonzero(kind[owners[idx]] == target)
    if not len(j):
        return -1.0
    # Greedy earliest firing with a fixed refractory interval is equivalent
    # to maximum cardinality interval scheduling for a fixed class and clip.
    # Adding earlier times cannot reduce this count.
    order = j[np.argsort(-score[j], kind="stable")]
    points = {}
    for p in order:
        clock = int(idx[p])
        key = (int(owners[clock]), int(label[p]))
        points.setdefault(key, []).append(clock)
        count = 0
        for times in points.values():
            nxt = -1
            for t in sorted(times):
                if t >= nxt:
                    count += 1
                    nxt = t + 9
        if count > limit:
            lower = score[p]
            higher = score[order[score[order] > lower]]
            if not len(higher):
                return float(np.nextafter(lower, np.float32(np.inf)))
            upper = higher[-1]
            return max(float(np.nextafter(lower, upper)), (float(lower) + float(upper)) / 2)
    return -1.0


def events(base, proposal, idx, owners, off, threshold, original=None):
    score, label = reduce_scores(proposal)
    use = score >= threshold
    if original is not None:
        bval, blabel = reduce_scores(base)
        original_hit = bval >= original
        label = np.where(original_hit, blabel, label)
        use |= original_hit
    return select(label[use], idx[use], owners, off)


def cutoffs(d, idx, mat, ordinary, near):
    value, label = reduce_scores(mat)
    rules = {}
    for tier, (clean, like) in CAPS.items():
        rules[tier] = max(
            bounded(value, label, idx, d.owners, d.kind, min(clean, ordinary), 0),
            bounded(value, label, idx, d.owners, d.kind, min(like, near), 1),
        )
    # Retain the previous gate and allow the additional route only if the
    # proposal exceeded every negative in both development control groups.
    controls = value[d.kind[d.owners[idx]] != 2]
    rules["preserve"] = float(controls.max()) + 0.05
    return rules


def adjusted(mat, penalty):
    """Second class accounts for most sound-alike alerts on development."""
    if not penalty:
        return mat
    out = mat.copy()
    out[:, 1] -= penalty
    return out


def apply(d, second, setting):
    """Full trajectory replay. Selection may use a sparse view of these same numbers."""
    ms = setting["ms"]
    base, other = branches(d.m, second, d.off, ms)
    mat = combine_evidence(base, other.get(setting["shape"]), setting["mix"])
    mat = adjusted(mat, setting["penalty"])
    idx = np.arange(len(mat))
    return events(base, mat, idx, d.owners, d.off, setting["threshold"], setting.get("original"))


def proposals(d, second, ms):
    base, other = branches(d.m, second, d.off, ms)
    if second is None:
        idx = np.flatnonzero(base.max(axis=1) >= -1)
        yield idx, base[idx], base[idx], "base", 0.0
        return
    keep = base.max(axis=1) >= -1
    for mat in other.values():
        keep |= mat.max(axis=1) >= -1
    idx = np.flatnonzero(keep)
    sparse = base[idx]
    for shape, raw in other.items():
        aux = raw[idx]
        for mix in [1.0] if shape == "wait" else [0.25, 0.5, 0.75, 1.0]:
            yield idx, sparse, combine_evidence(sparse, aux, mix), shape, mix
