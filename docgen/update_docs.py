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

The pages explain WHAT the code does in plain language (no code is shown).
With MISTRAL_API_KEY set, Mistral writes those explanations for every changed
function and a summary per file; without it, the docstring plus the inputs and
output in plain words are used.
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
from dataclasses import dataclass, field
from pathlib import Path

DOCS_DIR = Path(os.environ.get("DOCS_DIR", "docs/api"))
EXCLUDE = re.compile(os.environ.get("DOCS_EXCLUDE", r"(^|/)(tests?|docs|examples|docgen|venv)/|(^|/)\.[^/]+/|(^|/)(setup|conftest)\.py$"))
ZERO_SHA = "0" * 40
SKIPPED: list[str] = []  # .py files ignored because of DOCS_EXCLUDE

LINE_RE = re.compile(r"(`, line )\d+(?=\*)")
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
        SKIPPED.extend(f for f in files if EXCLUDE.search(f))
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
    SKIPPED.extend(f for f in changed + deleted if EXCLUDE.search(f))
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
    inputs: list[str] = field(default_factory=list)   # plain words, e.g. "country (text, default "DE")"
    output: str = ""                                  # plain words, e.g. "a number"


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


DOC_FORMAT = "2"  # bump when the page layout changes, so old pages get rewritten


def _hash(source: str) -> str:
    # Normalise whitespace so pure formatting changes don't count as changes.
    norm = "\n".join(line.rstrip() for line in source.strip().splitlines() if line.strip())
    return hashlib.sha256((DOC_FORMAT + norm).encode()).hexdigest()[:12]


PLAIN_TYPES = {
    "int": "a whole number", "float": "a number", "complex": "a number", "Decimal": "a number",
    "str": "text", "bytes": "raw bytes", "bool": "yes/no (true or false)",
    "list": "a list", "List": "a list", "Sequence": "a list", "Iterable": "a list",
    "tuple": "a group of values", "Tuple": "a group of values", "set": "a set of values",
    "dict": "a lookup table", "Dict": "a lookup table", "Mapping": "a lookup table",
    "None": "nothing", "datetime": "a date and time", "date": "a date", "Path": "a file path",
}


def _plain_type(annotation: ast.AST | None) -> str:
    """Turn a type hint into plain words: dict[str, float] -> 'a lookup table'."""
    if annotation is None:
        return ""
    text = ast.unparse(annotation).strip("'\"")
    if text.startswith("Optional["):
        inner = _plain_type(ast.parse(text[9:-1], mode="eval").body) if text.endswith("]") else ""
        return f"{inner} (optional)" if inner else "optional value"
    if "|" in text:
        parts = [p.strip() for p in text.split("|")]
        words = [PLAIN_TYPES.get(p.split("[")[0].split(".")[-1], "") for p in parts if p != "None"]
        words = [w for w in words if w]
        if words:
            return " or ".join(dict.fromkeys(words)) + (" (optional)" if "None" in parts else "")
        return "a value"
    return PLAIN_TYPES.get(text.split("[")[0].split(".")[-1], "a value")


def _plain_inputs(node: ast.AST) -> tuple[list[str], str]:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [], ""
    a = node.args
    positional = a.posonlyargs + a.args
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    pairs = list(zip(positional, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))
    inputs = []
    for arg, default in pairs:
        if arg.arg in ("self", "cls"):
            continue
        desc = _plain_type(arg.annotation)
        if default is not None:
            desc = f"{desc}, default {ast.unparse(default)}" if desc else f"default {ast.unparse(default)}"
        inputs.append(f"{arg.arg} ({desc})" if desc else arg.arg)
    if a.vararg:
        inputs.append(f"any number of extra values ({a.vararg.arg})")
    if a.kwarg:
        inputs.append(f"any extra named options ({a.kwarg.arg})")
    return inputs, _plain_type(node.returns)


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
        inputs, output = _plain_inputs(node)
        out.append(Symbol(
            name=f"{mod}.{short}", short=short, kind=kind,
            signature=_signature(node), docstring=ast.get_docstring(node) or "",
            source=src, hash=h, lineno=node.lineno, inputs=inputs, output=output,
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
FUNCTION_PROMPT = (
    "You write documentation that explains WHAT code does, for people who should "
    "not have to read the code. Explain this Python {kind} `{name}` in plain English.\n"
    "- Start with 1-3 sentences: what it does, and when or why it is used.\n"
    "- Then, if it applies, a short **Inputs** list and an **Output** line, in plain words.\n"
    "- Mention important rules, limits or side effects (e.g. saves to a database, raises an error).\n"
    "- No code, no code blocks, no type annotations, no headings.\n"
    "{hint}\n```python\n{source}\n```"
)

FILE_PROMPT = (
    "In 2-4 sentences of plain English, explain what this Python file is responsible "
    "for in the project and what it handles, for someone new to the team. "
    "No code, no headings, no list of function names.\n\n```python\n{source}\n```"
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


def ai_explain(prompt: str, what: str) -> str | None:
    """Mistral-written explanation, or None if no key is set or the call fails."""
    if not os.environ.get("MISTRAL_API_KEY"):
        return None
    try:
        text = _ask_mistral(prompt).strip()
        return text or None
    except Exception as exc:  # never fail the build because of the AI step
        print(f"  ! AI explanation failed for {what}: {exc}", file=sys.stderr)
        return None


KIND_LABEL = {"function": "Function", "async function": "Function (async)", "class": "Class", "method": "Method"}


def render(sym: Symbol, path: str) -> str:
    level = "###" if sym.kind == "method" else "##"
    hint = f"The developer's own description, use it as a hint: {sym.docstring}\n" if sym.docstring else ""
    text = ai_explain(
        FUNCTION_PROMPT.format(kind=sym.kind, name=sym.short, hint=hint, source=sym.source[:6000]), sym.name
    )
    if text:
        body = f"{text}\n\n<sub>Explanation written by AI from the code.</sub>"
    else:  # no AI: the docstring plus inputs/output in plain words
        body = sym.docstring or "_No explanation yet. Add a docstring, or set MISTRAL_API_KEY to have one written._"
        if sym.inputs:
            body += "\n\n**Takes:** " + ", ".join(sym.inputs)
        if sym.output and sym.output != "nothing":
            body += f"\n\n**Gives back:** {sym.output}"
    return (
        f"<!-- doc:start {sym.name} hash={sym.hash} -->\n"
        f"{level} `{sym.short}`\n\n"
        f"*{KIND_LABEL.get(sym.kind, sym.kind)} in `{path}`, line {sym.lineno}*\n\n"
        f"{body}\n\n"
        f"<!-- doc:end {sym.name} -->\n"
    )


def render_file_summary(key: str, digest: str, code: str, docstring: str) -> str:
    text = ai_explain(FILE_PROMPT.format(source=code[:12000]), key)
    body = text or docstring or "_No summary yet. Add a docstring at the top of the file, or set MISTRAL_API_KEY._"
    return (
        f"<!-- doc:start {key} hash={digest} -->\n"
        f"## What this file does\n\n{body}\n\n"
        f"<!-- doc:end {key} -->\n"
    )


# --------------------------------------------------------------------------- #
# 4. Merge into the existing doc file
# --------------------------------------------------------------------------- #
def doc_path_for(path: str) -> Path:
    return DOCS_DIR / Path(path).with_suffix(".md")


def update_doc(path: str, symbols: list[Symbol], code: str = "") -> dict[str, list[str]]:
    doc_file = doc_path_for(path)
    existing = doc_file.read_text() if doc_file.exists() else f"# `{path}`\n\n"
    file_key = f"{module_name(path)}.__file__"
    old = {m["name"]: m for m in SECTION_RE.finditer(existing)}
    new = {s.name: s for s in symbols}
    report = {"added": [], "changed": [], "removed": [], "summary": ""}

    # Replace changed sections / delete removed ones, in place.
    def repl(m: re.Match) -> str:
        name = m["name"]
        if name == file_key:
            return m.group(0)  # handled below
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
        if anchor is None and file_key in spans:
            anchor = spans[file_key]  # first symbol goes right after the file summary
        if anchor is None:
            first = SECTION_RE.search(text)
            anchor = first.start() if first else len(text)
            block = block + "\n"
        text = text[:anchor].rstrip("\n") + "\n\n" + block + text[anchor:]

    # File summary at the top: rewritten only when something in the file changed.
    # Files without functions/classes (scripts, settings) get a page too, as long
    # as they contain real code or a docstring (files with only imports are skipped).
    tree = ast.parse(code) if code.strip() else None
    tree_doc = (ast.get_docstring(tree) or "") if tree else ""
    top_level = [
        n for n in (tree.body if tree else [])
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
        and not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant)
                 and isinstance(n.value.value, str))  # the module docstring
    ]
    if symbols or top_level or tree_doc:
        digest = _hash(tree_doc + "".join(s.hash for s in symbols) + "".join(ast.unparse(n) for n in top_level))
        current = next((m for m in SECTION_RE.finditer(text) if m["name"] == file_key), None)
        if current is None or current["hash"] != digest:
            report["summary"] = "new" if current is None else "updated"
            block = render_file_summary(file_key, digest, code, tree_doc)
            if current is not None:
                text = text[:current.start()] + block + text[current.end():]
            else:
                first = SECTION_RE.search(text)
                at = first.start() if first else len(text)
                text = text[:at].rstrip("\n") + "\n\n" + block + "\n" + text[at:]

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
    print(f"Python files to document: {len(changed)} changed, {len(deleted)} deleted")
    for f in SKIPPED:
        print(f"  (skipped {f}: excluded by DOCS_EXCLUDE)")
    if not changed and not deleted:
        print("No Python changes to document in this push.")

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
        rep = update_doc(path, symbols, code)
        for n in rep["added"]:
            entries.append(f"- ✨ **New** `{n}`")
        for n in rep["changed"]:
            entries.append(f"- ✏️ **Updated** `{n}`")
        for n in rep["removed"]:
            entries.append(f"- 🗑️ **Removed** `{n}`")
        if rep["summary"] and not (rep["added"] or rep["changed"] or rep["removed"]):
            # only file-level code changed (e.g. a script without functions)
            label = "✨ **New file**" if rep["summary"] == "new" else "📄 **Updated file**"
            entries.append(f"- {label} `{path}`")
        note = f", file summary {rep['summary']}" if rep["summary"] else ""
        print(f"  {path}: +{len(rep['added'])} ~{len(rep['changed'])} -{len(rep['removed'])}{note}")

    write_changelog(entries, head_sha)
    if DOCS_DIR.exists():
        write_index()
    print(f"Done. {len(entries)} documentation change(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())