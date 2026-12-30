"""Count ambiguous lead-ins on development transcripts. No detector or new audio."""

from collections import Counter, defaultdict
import csv
import io
import json
import tarfile

from matchbox.vocabulary import LABEL, words
from scripts.nv_assets import PUBLIC
from scripts.nv_select import PLAN, key, targets
from .corpus import ROOT, dataset, digest, write


def prefixes(tokens, widths):
    for i, word in enumerate(tokens):
        if word in LABEL:
            for n in widths:
                if i >= n:
                    yield tokens[i - n : i], LABEL[word]


def count_contexts(train_positives, dev_positives, dev_parts, widths=(1, 2, 3, 4)):
    """Keep only counts for phrases seen before a target, never join two parts."""
    by_class = defaultdict(set)
    for tokens in train_positives:
        for preceding, label in prefixes(tuple(tokens), widths):
            by_class[preceding].add(label)

    # Keep the second set only to locate conflicting continuations in dev.
    # It never contributes to the dictionary of training contexts.
    expected = Counter()
    for tokens in dev_positives:
        expected.update(prefixes(tuple(tokens), widths))
    relevant = set(by_class) | {phrase for phrase, _ in expected}
    other, seen = Counter(), Counter()
    total = Counter(parts=0, tokens=0, targets=0)
    probe = Counter(other=0, target=0)
    for item in dev_parts:
        tokens = tuple(item)
        total.update(parts=1, tokens=len(tokens), targets=sum(t in LABEL for t in tokens))
        for i, t in enumerate(tokens):
            if i >= 2 and tokens[i - 2 : i] == ("what", "the"):
                probe["target" if t in LABEL else "other"] += 1
            for n in widths:
                if i < n:
                    continue
                phrase = tokens[i - n : i]
                if t in LABEL:
                    seen[phrase, LABEL[t]] += 1
                elif phrase in relevant:
                    other[phrase] += 1
    if seen != expected:
        raise ValueError("Transcript continuations disagree with the frozen selection")

    report = {}
    for n in widths:
        candidates = [(h, c, k) for (h, c), k in seen.items() if len(h) == n]
        report[str(n)] = dict(
            available=sum(k for h, c, k in candidates),
            also_precedes_nontarget=sum(k for h, c, k in candidates if other[h]),
            in_train_target_contexts=sum(k for h, c, k in candidates if h in by_class),
            in_train_same_class=sum(k for h, c, k in candidates if c in by_class.get(h, ())),
            nontarget_after_train_contexts=sum(other[h] for h in by_class if len(h) == n),
        )
    return dict(totals=dict(total), preceding_words=report, probe=dict(probe))


def parts(documents):
    """Read all annotations of the represented CC BY development recordings."""
    archive = PUBLIC / "annotations.tar.gz"
    found = set()
    with (
        tarfile.open(archive, "r:gz") as f,
        io.TextIOWrapper(f.extractfile(f.next()), encoding="utf-8-sig") as stream,
    ):
        for row in csv.DictReader(stream):
            doc = row["Document"]
            if doc in documents:
                found.add(doc)
                yield words(row["text"].replace("’", "'"))
    if found != documents:
        raise ValueError("Missing development transcripts")


def main():
    train, dev = dataset("train"), dataset("dev")
    documents = {r["recording"] for r in dev}
    if documents.intersection(r["recording"] for r in train):
        raise ValueError("Training and development documents overlap")
    selected = json.loads(PLAN.read_text())["rows"]
    text = {key(r): r["text"].split() for r in selected if r["kind"] == "target"}
    positive = [r for r in train if r["words"]]
    if any(targets(text[r["id"]]) != r["words"] for r in positive):
        raise ValueError("Training target mismatch")
    rows = [r for r in selected if r["doc"] in documents and r["kind"] == "target"]
    result = count_contexts(
        (text[r["id"]] for r in positive), (text[key(r)] for r in rows), parts(documents)
    )
    if result["totals"]["targets"] != sum(len(targets(text[key(r)])) for r in rows):
        raise ValueError("Development target mismatch")
    result.update(
        documents=len(documents),
        train_targets=sum(len(r["words"]) for r in positive),
        annotations_sha256=digest(PUBLIC / "annotations.tar.gz"),
        selection_sha256=digest(PLAN),
    )
    write(ROOT / "phrase-audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
