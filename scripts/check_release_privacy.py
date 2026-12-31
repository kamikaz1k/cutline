"""Privacy checks for the Git files intended for sharing.

Run from the repository root. Only --hub makes network requests.
No secret values or matched lines are printed.
Run a dedicated credential scanner and review the release manually as well.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

# Public examples use test-only addresses or loopback. Reject real private hosts.
_IP = rb"(?:100\.(?:6[4-9]|[78]\d|9\d|1[01]\d|12[0-7])|192\.168|172\.(?:1[6-9]|2\d|3[01])|10\.\d{1,3})\.\d{1,3}\.\d{1,3}"
RULES = {
    "personal host": rb"(?i)(?:(?:https?://|ssh://)" + _IP + rb"\b|[a-z0-9-]+\.ts\.net\b)",
    "home directory": rb"(?i)(?:/(?:Users|home)/[\w.-]+/|[a-z]:\\Users\\[^\\\s]+\\)",
    "cloud run": rb"(?:https?://modal\.com/apps/[\w.-]+/|\b(?:ap|vo|fc|ta|st|sb|cs)-[a-zA-Z0-9]{18,}\b)",
    "Apple team": rb"(?m)\bDEVELOPMENT_TEAM\s*=\s*[A-Z0-9]{10}\b",
    "physical device": rb"(?i)\b(?:00008[0-9a-f]{3}-[0-9a-f]{16}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})\b",
    "credential": rb"(?i)(?:-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|github_pat_[a-z0-9_]{20,}|gh[pousr]_[a-z0-9_]{24,}|hf_[a-z0-9]{24,}|AKIA[A-Z0-9]{16}|xox[baprs]-[a-z0-9-]{15,}|sk-[\w-]{28,}|[?&](?:access_token|api_key|x-amz-signature|x-goog-signature|token|secret)=[\w-]{12,})",
    "email": rb"(?i)\b[\w.+-]+@(?!users\.noreply\.github\.com\b)[A-Z0-9.-]+\.[A-Z]{2,}\b",
    "embedded recording": rb"(?i)data:(?:audio|video)/[^,]{1,100},[a-z0-9+/=]{100,}",
}
PATTERNS = {name: re.compile(rx) for name, rx in RULES.items()}
RESTRICTED = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:\..*)?|\.netrc|\.modal\.toml|\.npmrc|\.ssh|data-cache|"
    r"local\.xcconfig|device\.local|\.cache|\.hf|\.huggingface|xcuserdata)(?:/|$)|"
    r"\.(?:mp[34]|webm|wav|flac|caf|aiff|aac|m4a|ogg|opus|pcm|mov|local|mobileprovision|"
    r"p8|pfx|keychain|key|pem|p12|cer|zip|tar|zst|gz|pt|pth|np[yz]|bin|sqlite3?|db|"
    r"mlmodel|onnx|tzf|ckpt|safetensors|pkl|ipa|log|ses)$"
)
GENERATED = {
    "artifacts/detection/depth/w4/comparison.csv",
    "artifacts/detection/depth/w16/comparison.csv",
    "artifacts/podcasts/paired/NemoRapid.json",
    "models/detection/earlybird-e02/detector.json",
    "output/pdf/cutline-listening-choices.pdf",
    "output/cutline-huggingface/article.md",
    *("output/cutline-huggingface/space/" + name for name in (
        "README.md", "METHODS.md", "index.html", "metric.py", "aggregate.csv", "checks.csv"
    )),
}
# This report is linked by an immutable, checksummed experiment protocol.
# Only the reviewed aggregate counts and plan checksum may be shared.
SPLIT_SUMMARY = "artifacts/matchbox/naturalvoices/overlap.json"
SPLIT_SUMMARY_SHA256 = "7bb2db0da6feb47f306753c80dcdcb3cd98f2540f0a97964a07b2b1f9a09273b"
ICONS = {
    "apple/Assets.xcassets/AppIcon.appiconset/Cutline.png",
    "podcasts/App/Assets.xcassets/AppIcon.appiconset/Cutline.png",
}


def issues(name: str, contents: bytes) -> list[str]:
    result = []
    reviewed_summary = (
        name == SPLIT_SUMMARY
        and hashlib.sha256(contents).hexdigest() == SPLIT_SUMMARY_SHA256
    )
    if RESTRICTED.search(name) or (
        name.startswith(("artifacts/", "models/", "output/"))
        and name not in GENERATED and not reviewed_summary
    ):
        result.append("private or unreviewed generated file")
    if re.search(r"(?:^|/)(?:Comparison[^/]*|TunedReplay|PodcastMix\.labels|Example)\.json$", name):
        result.append("private replay fixture")
    if len(contents) > 2_000_000:
        result.append("large file")
    if name.endswith(".png"):
        # Re-review metadata if either app icon changes.
        if name not in ICONS or hashlib.sha256(contents).hexdigest() != "09dc84fe4b5c8b1491de897f56117b4a98cc7f1e9db52afa3aff1b40b95756cb":
            result.append("unreviewed image")
        return result
    if b"\0" in contents:
        result.append("unreviewed binary")
    for rule, rx in PATTERNS.items():
        if rx.search(contents):
            result.append(rule)
    return result


def git(*arguments):
    return subprocess.check_output(["git", *arguments])


def hub_issues(pin, info, refs, *, kind=None):
    """A changed ref or commit requires a new review, even if main looks familiar."""
    problems = []
    # The Space and model share the same ID. Only the reviewed static Space
    # is public. Keep the private default for every other preflight.
    public_space = kind == "space" and pin["id"] == "kamikaz1k/cutline"
    expect_private = not public_space
    if info.id != pin["id"] or info.private is not expect_private:
        problems.append("unexpected repository or visibility")
    if public_space and (
        getattr(info, "sdk", None) != "static"
        or getattr(info, "visibility", "public") not in ("public", None)
        or set(pin.get("space_sha256", {})) != {
            "index.html", "README.md", "METHODS.md", "aggregate.csv", "checks.csv", "metric.py"
        }
    ):
        problems.append("unexpected Space type or contents")
    if info.sha != pin["revision"]:
        problems.append("the reviewed commit is no longer current")
    if [(r.name, r.target_commit) for r in refs.branches] != [("main", pin["revision"])]:
        problems.append("branch list or target changed")
    if refs.tags or refs.converts or refs.pull_requests:
        problems.append("additional tags, conversions or pull requests need review")
    sizes = {entry.rfilename: entry.size for entry in info.siblings or []}
    if public_space and set(sizes) - {".gitattributes"} != set(pin.get("space_sha256", {})):
        problems.append("Space file list changed")
    # The Hub creates its own .gitattributes in the initial commit.
    if sizes.pop(".gitattributes", None) is None or len(sizes) != pin["files"]:
        problems.append("file count changed")
    if None in sizes.values() or sum(sizes.values()) != pin["bytes"]:
        problems.append("file sizes changed or unavailable")
    return problems


def check_hub(tree):
    """Compare live metadata with the commits that passed the full restore and history audit."""
    from huggingface_hub import HfApi

    pins = json.loads(git("show", tree + ":backups/remotes.json"))
    repos = {"model": "kamikaz1k/cutline", "dataset": "kamikaz1k/cutline-predictions",
             "space": "kamikaz1k/cutline"}
    if set(pins) != set(repos):
        raise ValueError("Unrecognized Hub inventory")
    api = HfApi(endpoint="https://huggingface.co", token=True)
    failures = []
    for kind, repo in repos.items():
        pin = pins[kind]
        if pin["id"] != repo or not re.fullmatch("[0-9a-f]{40}", pin["revision"]):
            raise ValueError("Unexpected Hub identifier")
        if kind == "space":
            for name, digest in pin["space_sha256"].items():
                content = git("show", tree + ":output/cutline-huggingface/space/" + name)
                if hashlib.sha256(content).hexdigest() != digest:
                    failures.append((kind, "the local comparison differs from the reviewed Space"))
        else:
            manifest = git("show", tree + ":backups/" + kind + ".json")
            if hashlib.sha256(manifest).hexdigest() != pin["manifest_sha256"]:
                failures.append((kind, "the local manifest differs from the reviewed archive"))
        info = api.repo_info(repo, repo_type=kind, files_metadata=True)
        refs = api.list_repo_refs(repo, repo_type=kind, include_pull_requests=True)
        problems = hub_issues(pin, info, refs, kind=kind)
        failures.extend((kind, problem) for problem in problems)
        print(f"Checked {kind} against {pin['revision'][:12]}.")
    return failures


def scan(staged=False, hub=False):
    if staged:
        trees = [git("write-tree").decode().strip()]
    else:
        trees = git("rev-list", "--all", "HEAD").decode().splitlines()
    blobs = {}
    failures = []
    for tree in trees:
        if not staged:
            meta = git("show", "-s", "--format=%an %ae %cn %ce %B", tree)
            failures.extend((tree[:10], rule) for rule in issues("commit metadata", meta))
        for row in git("ls-tree", "-rz", tree).split(b"\0"):
            if not row:
                continue
            fields, path = row.split(b"\t", 1)
            mode, kind, oid = fields.decode().split()
            label = path.decode()
            if mode not in {"100644", "100755"} or kind != "blob":
                failures.append((label, "unexpected file type"))
                continue
            blobs.setdefault(oid, set()).add(label)
    # Read Git's actual bytes, including files absent from the current checkout.
    with subprocess.Popen(
        ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as batch:
        for oid, paths in blobs.items():
            batch.stdin.write(oid.encode() + b"\n")
            batch.stdin.flush()
            found, kind, size = batch.stdout.readline().split()
            if found.decode() != oid or kind != b"blob":
                raise ValueError("Unexpected Git object")
            data = batch.stdout.read(int(size))
            if len(data) != int(size) or batch.stdout.read(1) != b"\n":
                raise ValueError("Incomplete Git object")
            for path in paths:
                failures.extend((path, reason) for reason in issues(path, data))
        batch.stdin.close()
    if batch.returncode:
        raise ValueError("Git object read failed")
    if hub:
        try:
            failures.extend(check_hub(trees[0] if staged else "HEAD"))
        except Exception as exc:
            # Keep request URLs, authentication details and remote errors out of reports.
            failures.append(("Hub", f"verification incomplete ({type(exc).__name__})"))
    for name, reason in sorted(set(failures)):
        print(f"{name}  {reason}")
    print(f"Checked {len(trees)} trees and {len(blobs)} distinct file versions. {len(failures)} findings.")
    return int(bool(failures))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true", help="Check the entire staged tree instead of local Git history.")
    parser.add_argument("--hub", action="store_true", help="Check the public Space and both private archives with the signed-in Hugging Face SDK.")
    args = parser.parse_args(argv)
    if not (Path(".git").is_dir() or Path(".git").is_file()):
        parser.error("Run from the repository root")
    return scan(staged=args.staged, hub=args.hub)


if __name__ == "__main__":
    raise SystemExit(main())
