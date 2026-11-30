#!/usr/bin/env python3
"""
Auto-documenter: keeps Markdown docs in sync with Python code on every push.

How it works
------------
1. Ask git which .py files changed between two commits (or scan all with --all).
2. Parse each file with `ast` and extract every module-level function, class,
   and method, with its signature, docstring, and a hash of its source code.
3. Open the matching doc file (docs/<path/to/file>.md). Every documented symbol
   lives between markers that carry the code hash:

       <!-- doc:start mypkg.utils.parse_date hash=3f9a1c2e -->
       ...
       <!-- doc:end mypkg.utils.parse_date -->

4. Compare:
     - symbol in code, not in doc   -> NEW feature  -> section appended
     - hash differs                 -> CHANGED code -> section replaced
     - symbol in doc, not in code   -> REMOVED      -> section deleted
     - hash identical               -> untouched (manual edits are kept)
5. Write a line per change to docs/CHANGELOG.md.

Optional: if MISTRAL_API_KEY is set, symbols without a docstring get a short
Mistral-written description instead of "No description".
Only changed symbols are ever sent to the AI.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(os.environ.get("DOCS_DIR", "docs/api"))
EXCLUDE = re.compile(os.environ.get("DOCS_EXCLUDE", r"(^|/)(tests?|docs|examples|docgen|venv)/|(^|/)\.[^/]+/|(^|/)(setup|conftest)\.py$"))
ZERO_SHA = "0" * 40

LINE_RE = re.compile(r"(defined in `[^`]+` line )\d+")
SECTION_RE = re.compile(
    r"<!-- doc:start (?P<name>\S+) hash=(?P<hash>\w+) -->\n(?P<body>.*?)<!-- doc:end (?P=name) -->\n?",
    re.DOTALL,
)


# --------------------------------------------------------------------------- #
# 1. Find changed files
# --------------------------------------------------------------------------- #
def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def changed_python_files(base: str | None, head: str) -> tuple[list[str], list[str]]:
    """Return (changed_or_added, deleted) .py paths."""
    if not base or base == ZERO_SHA:
        files = [f for f in git("ls-tree", "-r", "--name-only", head).splitlines() if f.endswith(".py")]
        return [f for f in files if not EXCLUDE.search(f)], []

    changed, deleted = [], []
    for line in git("diff", "--name-status", "-M", base, head).splitlines():
        parts = line.split("\t")
        status, paths = parts[0], parts[1:]
        if status.startswith("R"):  # renamed: old path deleted, new path changed
            old, new = paths
            if old.endswith(".py"):
                deleted.append(old)
            if new.endswith(".py"):
                changed.append(new)
        elif paths[0].endswith(".py"):
            (deleted if status == "D" else changed).append(paths[0])
    keep = lambda fs: [f for f in fs if not EXCLUDE.search(f)]
    return keep(changed), keep(deleted)


# --------------------------------------------------------------------------- #
# 2. Extract symbols from code
# --------------------------------------------------------------------------- #
@dataclass
class Symbol:
    name: str          # fully qualified, e.g. pkg.mod.Class.method
    short: str         # e.g. Class.method
    kind: str          # function | async function | class | method
    signature: str
    docstring: str
    source: str
    hash: str
    lineno: int


def module_name(path: str) -> str:
    p = Path(path).with_suffix("")
    parts = list(p.parts)
    if len(parts) > 1 and parts[0] in ("src", "lib"):
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or p.stem


def _signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix} {node.name}({ast.unparse(node.args)}){ret}"


def _hash(source: str) -> str:
    # Normalise whitespace so pure formatting changes don't count as changes.
    norm = "\n".join(line.rstrip() for line in source.strip().splitlines() if line.strip())
    return hashlib.sha256(norm.encode()).hexdigest()[:12]


def extract_symbols(path: str, code: str) -> list[Symbol]:
    tree = ast.parse(code, filename=path)
    mod = module_name(path)
    out: list[Symbol] = []

    def add(node, short, kind):
        src = ast.get_source_segment(code, node) or ""
        # include decorators in the source so decorator changes count
        if getattr(node, "decorator_list", None):
            deco = "\n".join("@" + ast.unparse(d) for d in node.decorator_list)
            src = deco + "\n" + src
        h = _hash(src)
        if kind == "class":
            # Methods are tracked separately, so a class only counts as changed
            # when its own header, decorators, docstring or attributes change.
            own = [n for n in node.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            deco = [ast.unparse(d) for d in node.decorator_list]
            h = _hash("\n".join([_signature(node), *deco, *(ast.unparse(n) for n in own)]))
        out.append(Symbol(
            name=f"{mod}.{short}", short=short, kind=kind,
            signature=_signature(node), docstring=ast.get_docstring(node) or "",
            source=src, hash=h, lineno=node.lineno,
        ))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            add(node, node.name, "async function" if isinstance(node, ast.AsyncFunctionDef) else "function")
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            add(node, node.name, "class")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    not item.name.startswith("_") or item.name == "__init__"
                ):
                    add(item, f"{node.name}.{item.name}", "method")
    return _merge_duplicates(out)


def _is_overload(sym: Symbol) -> bool:
    first = sym.source.lstrip().splitlines()[0] if sym.source.strip() else ""
    return first.startswith("@overload") or first.startswith("@typing.overload")


def _merge_duplicates(symbols: list[Symbol]) -> list[Symbol]:
    """One section per name: @overload stubs and @x.setter/deleter variants
    are folded into the main definition, but all of them feed the hash so a
    change to any variant still counts as a change."""
    groups: dict[str, list[Symbol]] = {}
    for s in symbols:
        groups.setdefault(s.name, []).append(s)
    merged = []
    for s in symbols:
        group = groups.get(s.name)
        if group is None:
            continue  # already emitted
        if len(group) == 1:
            merged.append(s)
        else:
            main = next((g for g in group if not _is_overload(g)), group[0])
            main.hash = _hash("\n".join(g.source for g in group))
            main.lineno = group[0].lineno
            merged.append(main)
        groups.pop(s.name)
    return merged


# --------------------------------------------------------------------------- #
# 3. Render a symbol as Markdown (docstring, or AI fallback)
# --------------------------------------------------------------------------- #
PROMPT = (
    "Write concise Markdown documentation for this Python {kind}. "
    "One-sentence summary, then a short 'Parameters' and 'Returns' list if "
    "applicable. No headings, and do not repeat the source code.\n\n"
    "```python\n{source}\n```"
)


def _ask_mistral(prompt: str) -> str:
    """One chat request to Mistral, using the official `mistralai` library."""
    try:
        from mistralai.client import Mistral   # mistralai 3.x
    except ImportError:
        from mistralai import Mistral          # mistralai 1.x
    server = os.environ.get("MISTRAL_SERVER_URL")  # e.g. a self-hosted endpoint
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"], **({"server_url": server} if server else {}))
    resp = client.chat.complete(
        model=os.environ.get("DOCS_MODEL", "mistral-small-latest"),
        max_tokens=400,
        messages=[{"role": "user", "content": prompt}],
    )
    content = resp.choices[0].message.content
    if isinstance(content, list):  # some models return text chunks
        content = "".join(getattr(c, "text", "") for c in content)
    return content or ""


def ai_describe(sym: Symbol) -> str | None:
    """Mistral-written description, or None if no key is set or the call fails."""
    if not os.environ.get("MISTRAL_API_KEY"):
        return None
    try:
        text = _ask_mistral(PROMPT.format(kind=sym.kind, source=sym.source[:6000])).strip()
        return text or None
    except Exception as exc:  # never fail the build because of the AI step
        print(f"  ! AI description failed for {sym.name}: {exc}", file=sys.stderr)
        return None


def render(sym: Symbol, path: str) -> str:
    level = "###" if sym.kind == "method" else "##"
    ai_text = None if sym.docstring else ai_describe(sym)
    desc = sym.docstring or ai_text or "_No description yet._"
    ai_note = "\n\n<sub>Description generated automatically.</sub>" if ai_text else ""
    return (
        f"<!-- doc:start {sym.name} hash={sym.hash} -->\n"
        f"{level} `{sym.short}`\n\n"
        f"*{sym.kind}* · defined in `{path}` line {sym.lineno}\n\n"
        f"```python\n{sym.signature}\n```\n\n"
        f"{desc}{ai_note}\n\n"
        f"<!-- doc:end {sym.name} -->\n"
    )


# --------------------------------------------------------------------------- #
# 4. Merge into the existing doc file
# --------------------------------------------------------------------------- #
def doc_path_for(path: str) -> Path:
    return DOCS_DIR / Path(path).with_suffix(".md")


def update_doc(path: str, symbols: list[Symbol]) -> dict[str, list[str]]:
    doc_file = doc_path_for(path)
    existing = doc_file.read_text() if doc_file.exists() else f"# `{module_name(path)}`\n\nSource: `{path}`\n\n"
    old = {m["name"]: m for m in SECTION_RE.finditer(existing)}
    new = {s.name: s for s in symbols}
    report = {"added": [], "changed": [], "removed": []}

    # Replace changed sections / delete removed ones, in place.
    def repl(m: re.Match) -> str:
        name = m["name"]
        if name not in new:
            report["removed"].append(name)
            return ""
        sym = new[name]
        if sym.hash != m["hash"]:
            report["changed"].append(name)
            return render(sym, path)
        # Unchanged code: keep the section exactly (incl. manual edits),
        # only refresh the line number in case code above it moved.
        return LINE_RE.sub(lambda l: f"{l[1]}{sym.lineno}", m.group(0), count=1)

    text = SECTION_RE.sub(repl, existing)

    # Insert new symbols in code order: right after the nearest preceding
    # symbol that is already documented (methods land inside their class).
    for i, sym in enumerate(symbols):
        if sym.name in old:
            continue
        report["added"].append(sym.name)
        block = render(sym, path)
        spans = {m["name"]: m.end() for m in SECTION_RE.finditer(text)}
        anchor = next((spans[p.name] for p in reversed(symbols[:i]) if p.name in spans), None)
        if anchor is None:
            first = SECTION_RE.search(text)
            anchor = first.start() if first else len(text)
            block = block + "\n"
        text = text[:anchor].rstrip("\n") + "\n\n" + block + text[anchor:]

    text = re.sub(r"\n{3,}", "\n\n", text)
    if text != existing:
        doc_file.parent.mkdir(parents=True, exist_ok=True)
        doc_file.write_text(text)
    return report


def write_changelog(entries: list[str], head: str) -> None:
    if not entries:
        return
    log = DOCS_DIR / "CHANGELOG.md"
    header = "# Documentation changelog\n\n"
    old = log.read_text() if log.exists() else header
    body = old[len(header):] if old.startswith(header) else old
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    short = head[:7] if head != "WORKTREE" else "local"
    block = f"## {stamp} · `{short}`\n\n" + "\n".join(entries) + "\n\n"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(header + block + body)


def write_index() -> None:
    pages = sorted(p for p in DOCS_DIR.rglob("*.md") if p.name not in ("index.md", "CHANGELOG.md"))
    lines = ["# API documentation\n", "_Auto-generated. Edit docstrings in the code, not these pages._\n"]
    for p in pages:
        rel = p.relative_to(DOCS_DIR)
        lines.append(f"- [{rel.with_suffix('').as_posix().replace('/', '.')}]({rel.as_posix()})")
    lines.append("\nSee [CHANGELOG.md](CHANGELOG.md) for what changed in each push.\n")
    (DOCS_DIR / "index.md").write_text("\n".join(lines))


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="commit before the push (github.event.before)")
    ap.add_argument("--head", default="HEAD", help="commit after the push (default HEAD)")
    ap.add_argument("--all", action="store_true", help="document every tracked .py file")
    args = ap.parse_args()

    head_sha = git("rev-parse", args.head).strip()
    changed, deleted = changed_python_files(None if args.all else args.base, head_sha)
    print(f"Changed: {len(changed)} file(s), deleted: {len(deleted)} file(s)")

    entries: list[str] = []
    for path in deleted:
        f = doc_path_for(path)
        if f.exists():
            f.unlink()
            entries.append(f"- 🗑️ **Removed module** `{module_name(path)}` (`{path}` deleted)")

    for path in changed:
        try:
            code = git("show", f"{head_sha}:{path}")
            symbols = extract_symbols(path, code)
        except (subprocess.CalledProcessError, SyntaxError) as exc:
            print(f"  ! skipping {path}: {exc}", file=sys.stderr)
            continue
        rep = update_doc(path, symbols)
        for n in rep["added"]:
            entries.append(f"- ✨ **New** `{n}`")
        for n in rep["changed"]:
            entries.append(f"- ✏️ **Updated** `{n}`")
        for n in rep["removed"]:
            entries.append(f"- 🗑️ **Removed** `{n}`")
        print(f"  {path}: +{len(rep['added'])} ~{len(rep['changed'])} -{len(rep['removed'])}")

    write_changelog(entries, head_sha)
    if DOCS_DIR.exists():
        write_index()
    print(f"Done. {len(entries)} documentation change(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
