# /// script
# requires-python = ">=3.11"
# dependencies = ["github-slugger==0.0.3", "markdown-it-py>=3,<5"]
# ///
"""Check relative Markdown links against what Git will actually publish.

Run with uv run scripts/check_doc_links.py [--staged] from the repo root.
No requests are made to link destinations. Review external sites signed out.
"""

import argparse
import posixpath
import subprocess
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

from github_slugger import GithubSlugger
from markdown_it import MarkdownIt


def git(*args):
    return subprocess.check_output(["git", *args]).decode("utf-8")


def parse(markdown, source):
    tokens = markdown.parse(source)
    slugger = GithubSlugger()
    headings, links = set(), []
    for i, block in enumerate(tokens):
        if block.type != "inline":
            continue
        if i and tokens[i - 1].type == "heading_open":
            title = "".join(t.content for t in block.children if t.type in {"text", "code_inline"})
            headings.add(slugger.slug(title))
        for token in block.children:
            if token.type in {"link_open", "image"}:
                url = token.attrGet("href" if token.type == "link_open" else "src")
                links.append((block.map[0] + 1, url))
    return headings, links


def check(tree):
    files = set(git("ls-tree", "-rz", "--name-only", tree).rstrip("\0").split("\0"))
    folders = {str(parent) for f in files for parent in PurePosixPath(f).parents}
    paths = files | folders
    markdown = MarkdownIt("commonmark").enable(["table", "strikethrough"])
    docs = {
        f: parse(markdown, git("show", f"{tree}:{f}"))
        for f in sorted(files) if f.lower().endswith(".md")
    }
    checked = 0
    errors = []
    for name, (_, links) in docs.items():
        for line, url in links:
            parts = urlsplit(url)
            if parts.scheme or parts.netloc:
                continue
            raw = unquote(parts.path)
            dest = name
            if raw:
                dest = posixpath.normpath(posixpath.join(posixpath.dirname(name), raw)).lstrip("/")
            checked += 1
            if not url or dest not in paths:
                errors.append(f"{name}:{line} missing Git path {url!r}")
            elif parts.fragment and dest in docs and unquote(parts.fragment) not in docs[dest][0]:
                errors.append(f"{name}:{line} missing heading {url!r}")
    return len(docs), checked, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true", help="check the index instead of HEAD")
    args = parser.parse_args()
    tree = git("write-tree").strip() if args.staged else "HEAD"
    count, checked, errors = check(tree)
    for error in errors:
        print(error)
    print(f"Checked {checked} internal links in {count} Markdown files. {len(errors)} errors.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
