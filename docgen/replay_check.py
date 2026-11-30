#!/usr/bin/env python3
"""
Replay your repo's real history through the documenter, as if every commit
were a push, and check the result against a fresh full build.

    python docgen/replay_check.py <start-commit> [end-commit]

Run it from your repo's root. Nothing in your repo is changed: the docs are
written to a temporary folder. It passes when the docs built push by push are
identical to docs built from scratch at the end commit.
"""
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT = Path(__file__).with_name("update_docs.py")
SECTION = re.compile(r"<!-- doc:start (\S+) hash=(\w+) -->\n(.*?)<!-- doc:end \1 -->", re.S)


def git(*a):
    return subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout.strip()


def run(docs, *args):
    env = {**os.environ, "DOCS_DIR": str(docs)}
    env.pop("MISTRAL_API_KEY", None)  # never spend API credits in a test
    out = subprocess.run([sys.executable, str(SCRIPT), *args], env=env, capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"update_docs.py failed:\n{out.stderr}")
    m = re.search(r"Done\. (\d+)", out.stdout)
    return int(m[1]) if m else 0


def sections(docs):
    out = {}
    for p in Path(docs).rglob("*.md"):
        if p.name not in ("index.md", "CHANGELOG.md"):
            out[str(p.relative_to(docs))] = [(m[1], m[2], m[3]) for m in SECTION.finditer(p.read_text())]
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    start = git("rev-parse", sys.argv[1])
    end = git("rev-parse", sys.argv[2] if len(sys.argv) > 2 else "HEAD")
    commits = git("rev-list", "--first-parent", "--reverse", f"{start}..{end}").split()
    tmp = Path(tempfile.mkdtemp(prefix="docreplay-"))
    inc, fresh = tmp / "incremental", tmp / "fresh"

    t0 = time.time()
    first = run(inc, "--all", "--head", start)
    print(f"First full build at {start[:7]}: {first} sections in {time.time() - t0:.1f}s")

    t0, prev, total = time.time(), start, 0
    for c in commits:
        n = run(inc, "--base", prev, "--head", c)
        if n:
            print(f"  {c[:7]} {git('log', '-1', '--format=%s', c)[:60]}  ->  {n} doc change(s)")
        total += n
        prev = c
    print(f"Replayed {len(commits)} pushes in {time.time() - t0:.1f}s, {total} doc changes")

    run(fresh, "--all", "--head", end)
    a, b = sections(inc), sections(fresh)
    problems = [f for f in a.keys() | b.keys() if a.get(f) != b.get(f)]
    if problems:
        print(f"FAIL: {len(problems)} doc file(s) differ from a fresh build, e.g. {sorted(problems)[:3]}")
        print(f"Compare: {inc}  vs  {fresh}")
        sys.exit(1)
    print(f"PASS: push-by-push docs are identical to a fresh build ({sum(map(len, b.values()))} sections).")


if __name__ == "__main__":
    main()
