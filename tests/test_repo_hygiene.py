"""Repository-level guards: nothing needed at runtime may be git-ignored or cyclic."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def _git_check_ignore(paths, verbose=False, no_index=False) -> list[str]:
    """`git check-ignore` over many paths, NUL-separated both ways (no newline
    translation on Windows). Returns the raw NUL-separated fields."""
    args = ["git", "check-ignore", "-z", "--stdin"] + (["-v"] if verbose else []) + (["--no-index"] if no_index else [])
    result = subprocess.run(args, input="\0".join(paths).encode("utf-8"), capture_output=True, cwd=ROOT)
    return [field for field in result.stdout.decode("utf-8").split("\0") if field]


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_no_source_file_is_git_ignored():
    """No source file may be hidden by .gitignore (it would silently miss the commit).
    Local-only files listed in .git/info/exclude are deliberate and allowed."""
    files = [str(p.relative_to(ROOT)) for d in ("src", "tests", "scripts") for p in (ROOT / d).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts]
    out = _git_check_ignore(files, verbose=True)
    # -v -z output: source NUL linenum NUL pattern NUL path NUL, per match
    hidden = [out[i + 3] for i in range(0, len(out) - 3, 4) if out[i] != ".git/info/exclude"]
    assert hidden == [], "git-ignored source files:\n" + "\n".join(hidden)


@pytest.mark.parametrize("module", [
    "src.api.main",
    "src.core.domain",
    "src.core.scout",
    "src.core.tools",
    "src.core.tensorzero_config",
    "src.domains.example",
])
def test_module_imports_cleanly_on_its_own(module):
    """Import each module first, in a fresh interpreter: catches import cycles
    that a warm test process would hide."""
    code = f"import importlib; importlib.import_module({module!r})"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                            env=os.environ.copy())
    assert result.returncode == 0, result.stderr[-2000:]


def test_core_never_imports_a_domain():
    """Dependency rule: domains depend on the core, never the other way round.
    The core finds domains only by name, through src/core/domain.py's loader."""
    import ast

    # The loader's package name is the one sanctioned mention.
    allowed = {("src/core/domain.py", "src.domains")}

    def domain_refs(tree):
        docstrings = {
            id(node.body[0].value) for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                yield from (a.name for a in node.names if a.name.split(".")[:2] == ["src", "domains"])
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[:2] == ["src", "domains"]:
                    yield node.module
                elif node.module == "src" and any(a.name == "domains" for a in node.names):
                    yield "from src import domains"
            elif (isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
                  and ("src.domains" in node.value or "src/domains" in node.value)):
                yield node.value  # importlib.import_module("src.domains..."), __import__, paths

    offenders = []
    for d in ("src/core", "src/api", "src/services", "src/utils"):
        for p in (ROOT / d).rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            for ref in domain_refs(ast.parse(p.read_text(encoding="utf-8"))):
                if (rel, ref) not in allowed:
                    offenders.append(f"{rel}: {ref}")
    assert offenders == [], f"core code referring to domain code: {offenders}"


@pytest.mark.parametrize("snippet", [
    "import src.domains.some_pack",
    "from src.domains.some_pack import config",
    "from src import domains",
    "importlib.import_module('src.domains.some_pack.services.client')",
    "STATIC = Path('src/domains/some_pack/static')",
])
def test_dependency_guard_catches(snippet, tmp_path, monkeypatch):
    """The guard above must flag each way core code could reach into a domain."""
    fake_root = tmp_path
    (fake_root / "src/core").mkdir(parents=True)
    (fake_root / "src/core/bad.py").write_text(f'"""mentions src/domains in a docstring: fine"""\n{snippet}\n')
    for d in ("src/api", "src/services", "src/utils"):
        (fake_root / d).mkdir(parents=True)
    monkeypatch.setattr(__import__(__name__), "ROOT", fake_root)
    with pytest.raises(AssertionError, match="bad.py"):
        test_core_never_imports_a_domain()


def test_dependency_guard_ignores_docstrings(tmp_path, monkeypatch):
    for d in ("src/core", "src/api", "src/services", "src/utils"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "src/core/ok.py").write_text('"""The pack lives in src/domains/x and src.domains.x."""\n')
    monkeypatch.setattr(__import__(__name__), "ROOT", tmp_path)
    test_core_never_imports_a_domain()


def test_no_domain_specific_files_left_at_the_root():
    for name in ("mcp.json", "templates", "static"):
        assert not (ROOT / name).exists(), f"{name} belongs in its domain package"


def _setuptools_view():
    """What setuptools' package discovery would ship, modelled without setuptools
    (not installed in every dev env): find_namespace_packages semantics for the
    [tool.setuptools.packages.find] options, case-sensitive matching."""
    from fnmatch import fnmatchcase

    from _helpers import load_toml

    tool = load_toml(ROOT / "pyproject.toml")["tool"]["setuptools"]
    find = tool["packages"]["find"]
    include, exclude = find.get("include", ["*"]), find.get("exclude", [])
    namespaces = find.get("namespaces", True)

    packages = set()
    for directory in [ROOT / "src", *(p for p in (ROOT / "src").rglob("*") if p.is_dir())]:
        rel = directory.relative_to(ROOT).parts
        if "__pycache__" in rel or any("." in part for part in rel):
            continue  # not importable as a package
        if not namespaces and not (directory / "__init__.py").exists():
            continue
        name = ".".join(rel)
        if any(fnmatchcase(name, pat) for pat in include) and not any(fnmatchcase(name, pat) for pat in exclude):
            packages.add(name)
    return packages, tool.get("package-data", {}).get("*", [])


def test_packaging_includes_every_src_package():
    """A non-editable install must contain all of `src.*` (not `core`, `api`... at top level)."""
    packages, _ = _setuptools_view()
    code_packages = {".".join(p.parent.relative_to(ROOT).parts) for p in (ROOT / "src").rglob("__init__.py")}
    assert "src" in code_packages and code_packages - packages == set()


def test_packaging_ships_the_data_files_domains_read():
    """package_data globs are matched relative to each package directory."""
    from fnmatch import fnmatchcase

    packages, globs = _setuptools_view()
    data_files = [p for p in (ROOT / "src").rglob("*")
                  if p.is_file() and p.suffix not in {".py", ".pyc"} and "__pycache__" not in p.parts]
    assert data_files, "expected templates/static/json data files under src/"
    unshipped = [
        p.relative_to(ROOT).as_posix() for p in data_files
        if ".".join(p.parent.relative_to(ROOT).parts) not in packages
        or not any(fnmatchcase(p.name, g) for g in globs)
    ]
    assert unshipped == [], f"data files a wheel would leave out: {unshipped}"


def test_packaging_view_notices_exclusions(monkeypatch):
    """Guard the guard: an exclude pattern must be reflected."""
    import _helpers

    real = _helpers.load_toml

    def with_exclude(path):
        data = real(path)
        if path.name == "pyproject.toml":
            data["tool"]["setuptools"]["packages"]["find"]["exclude"] = ["src.domains*"]
        return data

    monkeypatch.setattr(_helpers, "load_toml", with_exclude)
    with pytest.raises(AssertionError):
        test_packaging_includes_every_src_package()


def test_relative_links_in_docs_resolve():
    import re

    docs = [p for p in (ROOT / "README.md", ROOT / "REPO_OVERVIEW.md", *(ROOT / "docs").rglob("*.md")) if p.exists()]
    link = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")
    broken = []
    for doc in docs:
        for target in link.findall(doc.read_text(encoding="utf-8")):
            if "://" in target or target.startswith("mailto:"):
                continue
            if not (doc.parent / target).exists():
                broken.append(f"{doc.relative_to(ROOT).as_posix()} -> {target}")
    assert broken == [], f"broken relative links: {broken}"


# Names that must never reach the shared repository (e.g. from local-only domain
# packs) are listed one regex per line in .git/info/private-traces. That file is
# inside .git, so the list itself is never committed; without it the check is skipped.
_PRIVATE_TRACES_FILE = ROOT / ".git" / "info" / "private-traces"


def _committable_files() -> list[str]:
    """What a fresh commit of this working tree would contain: tracked and new
    files, minus everything ignored (including .git/info/exclude)."""
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                            capture_output=True, cwd=ROOT, check=True).stdout.decode("utf-8").split("\0")
    listed = [rel for rel in listed if rel]
    ignored = set(_git_check_ignore(listed, no_index=True))
    return [rel for rel in listed if rel not in ignored and (ROOT / rel).is_file()]


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_no_tracked_file_is_excluded():
    """A tracked file that matches an exclude rule would still be committed on
    top of the current history; untrack it (git rm --cached) or start fresh."""
    tracked = subprocess.run(["git", "ls-files", "-z"], capture_output=True, cwd=ROOT, check=True
                             ).stdout.decode("utf-8").split("\0")
    tracked = [rel for rel in tracked if rel and (ROOT / rel).exists()]
    assert _git_check_ignore(tracked, no_index=True) == []


@pytest.mark.skipif(not _PRIVATE_TRACES_FILE.exists(), reason="no .git/info/private-traces list")
def test_committable_files_carry_no_private_traces():
    import re

    patterns = [line.strip() for line in _PRIVATE_TRACES_FILE.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")]
    pattern = re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)
    hits = []
    for rel in _committable_files():
        try:
            text = (ROOT / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{rel}:{n}: {line.strip()[:120]}")
    assert hits == [], "private traces in committable files:\n" + "\n".join(hits[:60])
