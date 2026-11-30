"""A kernel's public API, read from its source, and the version-bump rule for it.

`version` in build.toml selects the Hub branch v<version> that users pin, and an
upload to an existing branch replaces what is there. AGENTS.md ("Kernel versions")
says when it must go up: for any change to the public API, additions included, except
appended optional parameters, and additions in [torch-noarch] or stable-ABI kernels,
whose every published variant is rebuilt. This checks that rule between two trees of
a kernel: the pull request's and its base branch's.

The public API, read statically (nothing is built or imported):

  - the names exported by torch-ext/<package>/__init__.py (its __all__, or else its
    public top-level and relatively imported names), with the signature of each
    function, and of each class's __init__ and forward;
  - the classes of the package's `layers` module, with their forward signature;
  - for compiled kernels, the schema of each Torch op defined in torch-ext/*.cpp
    (`ops.def("...")`, `m.def("...")`).

What it can't read (a computed __all__, `import *`, a syntax error) makes the API
unreadable: a warning to check the version by hand, never a guess.

  python3 scripts/kernel_api.py show <kernel>
  python3 scripts/kernel_api.py check <kernel> --base origin/main
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_wrapping  # noqa: E402
from check_wrapping import Finding  # noqa: E402

POSITIONAL = ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD")
VARIADIC = ("VAR_POSITIONAL", "VAR_KEYWORD")
CLASS_MEMBERS = ("__init__", "forward")
# A Torch op definition: ops.def("schema") or m.def("schema"), where the schema may be
# split over adjacent string literals.
OP_DEF = re.compile(r'\b\w+\s*\.\s*def\s*\(\s*((?:"(?:[^"\\]|\\.)*"\s*)+)[,)]')
STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')


@dataclass(frozen=True)
class Param:
    name: str
    kind: str
    has_default: bool


Signature = tuple[Param, ...]


@dataclass
class Export:
    kind: str  # "function", "class" or "other" (compared by name only)
    signatures: dict[str, Signature] = field(default_factory=dict)  # "" for a function


@dataclass
class Api:
    exports: dict[str, Export] = field(default_factory=dict)
    layers: dict[str, Export] = field(default_factory=dict)
    ops: dict[str, str] = field(default_factory=dict)
    version: int | None = None
    exempt: bool = False  # additions need no bump: [torch-noarch] or stable ABI
    unreadable: list[str] = field(default_factory=list)


@dataclass
class Changes:
    breaking: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)


# --------------------------------------------------------------------- reading


def _signature(args: ast.arguments, method: bool = False) -> Signature:
    positional = [(a, "POSITIONAL_ONLY") for a in args.posonlyargs]
    positional += [(a, "POSITIONAL_OR_KEYWORD") for a in args.args]
    first_default = len(positional) - len(args.defaults)
    params = [
        Param(a.arg, kind, i >= first_default) for i, (a, kind) in enumerate(positional)
    ]
    if method and params:
        params = params[1:]  # self
    if args.vararg:
        params.append(Param(args.vararg.arg, "VAR_POSITIONAL", False))
    params += [
        Param(a.arg, "KEYWORD_ONLY", d is not None)
        for a, d in zip(args.kwonlyargs, args.kw_defaults)
    ]
    if args.kwarg:
        params.append(Param(args.kwarg.arg, "VAR_KEYWORD", False))
    return tuple(params)


class _Package:
    """Reads names and signatures across the package's modules."""

    def __init__(self, pkg_dir: Path):
        self.pkg_dir = pkg_dir.resolve()  # compared with resolved candidates below
        self.trees: dict[Path, ast.Module | None] = {}
        self.problems: list[str] = []

    def module_file(self, base: Path, module: str | None, level: int) -> Path | None:
        here = base.parent
        for _ in range(level - 1):
            here = here.parent
        target = here.joinpath(*module.split(".")) if module else here
        for candidate in (target.with_suffix(".py"), target / "__init__.py"):
            if candidate.is_file() and self.pkg_dir in candidate.resolve().parents:
                return candidate
        return None

    def tree(self, path: Path) -> ast.Module | None:
        if path not in self.trees:
            try:
                self.trees[path] = ast.parse(path.read_text(encoding="utf-8"))
            except (OSError, SyntaxError, UnicodeDecodeError) as e:
                self.trees[path] = None
                self.problems.append(
                    f"{path.relative_to(self.pkg_dir.parent)}: {type(e).__name__}"
                )
        return self.trees[path]

    def resolve(self, path: Path, name: str, depth: int = 0) -> Export:
        """The export `name` as module `path` defines or imports it."""
        tree = self.tree(path)
        if tree is None or depth > 8:
            return Export("other")
        for node in reversed(tree.body):  # the last binding wins, as in Python
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == name:
                    return Export("function", {"": _signature(node.args)})
            elif isinstance(node, ast.ClassDef) and node.name == name:
                sigs = {
                    m.name: _signature(m.args, method=True)
                    for m in node.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and m.name in CLASS_MEMBERS
                }
                return Export("class", sigs)
            elif isinstance(node, ast.ImportFrom) and node.level > 0:
                for alias in node.names:
                    if (alias.asname or alias.name) == name:
                        target = self.module_file(path, node.module, node.level)
                        if target is None:  # a submodule, e.g. `from . import layers`
                            return Export("other")
                        return self.resolve(target, alias.name, depth + 1)
        return Export("other")

    def public_names(self, path: Path) -> list[str] | None:
        """__all__ if it is a literal list or tuple, else the public names it defines
        or imports relatively. None if the module can't be read."""
        tree = self.tree(path)
        if tree is None:
            return None
        declared: list[str] | None = None
        defined: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
                    try:
                        value = ast.literal_eval(node.value)
                    except (ValueError, TypeError, SyntaxError):
                        self.problems.append(f"{path.name}: __all__ is computed")
                        return None
                    if not all(isinstance(v, str) for v in value):
                        self.problems.append(
                            f"{path.name}: __all__ isn't a list of names"
                        )
                        return None
                    if isinstance(node, ast.AugAssign):
                        declared = (declared or []) + list(value)
                    else:
                        declared = list(value)
                    continue
                for t in targets:
                    if isinstance(t, ast.Name):
                        defined.append(t.id)
            elif isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                defined.append(node.name)
            elif isinstance(node, ast.ImportFrom) and node.level > 0:
                for alias in node.names:
                    if alias.name == "*":
                        self.problems.append(f"{path.name}: `from ... import *`")
                        return None
                    defined.append(alias.asname or alias.name)
        if declared is not None:
            return declared
        return [n for n in dict.fromkeys(defined) if not n.startswith("_")]


def _ops(torch_ext: Path) -> dict[str, str]:
    ops: dict[str, str] = {}
    for src in sorted(torch_ext.rglob("*.cpp")):
        try:
            text = src.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in OP_DEF.finditer(text):
            schema = " ".join("".join(STRING.findall(m.group(1))).split())
            name = schema.split("(", 1)[0].strip()
            if name and "(" in schema:  # a schema, not just a name
                ops[name] = schema
    return ops


def read_api(kernel_dir: Path) -> Api:
    api = Api()
    kernel_dir = kernel_dir.resolve()
    try:
        config_dir, cfg = check_wrapping.load_config(kernel_dir)
    except (OSError, ValueError) as e:  # tomllib.TOMLDecodeError is a ValueError
        api.unreadable.append(f"build.toml: {type(e).__name__}")
        return api
    general = cfg.get("general", {})
    version = general.get("version")
    if isinstance(version, int) and not isinstance(version, bool):
        api.version = version
    api.exempt = "torch-noarch" in cfg or bool(cfg.get("torch", {}).get("stable-abi"))
    name = general.get("name") or kernel_dir.name
    pkg_dir = config_dir / "torch-ext" / name.replace("-", "_")
    api.ops = _ops(config_dir / "torch-ext")
    init = pkg_dir / "__init__.py"
    if not init.is_file():
        api.unreadable.append(f"no torch-ext/{pkg_dir.name}/__init__.py")
        return api
    pkg = _Package(pkg_dir)
    names = pkg.public_names(init)
    if names is not None:
        api.exports = {n: pkg.resolve(init, n) for n in names}
    layers_file = pkg.module_file(init, "layers", 1)
    if layers_file is not None:
        layer_names = pkg.public_names(layers_file)
        if layer_names is not None:
            api.layers = {
                n: e
                for n in layer_names
                if (e := pkg.resolve(layers_file, n)).kind == "class"
            }
    api.unreadable += pkg.problems
    return api


# ------------------------------------------------------------------- comparing


def _describe(p: Param) -> str:
    return f'"{p.name}"'


def compare_signatures(where: str, old: Signature, new: Signature) -> list[str]:
    """Breaking changes from `old` to `new`: removed, renamed or reordered parameters,
    a changed kind, a removed default, a new required parameter."""
    out = []
    new_by_name = {p.name: p for p in new}
    old_names = {p.name for p in old}
    for p in old:
        q = new_by_name.get(p.name)
        if q is None:
            out.append(f"{where}: parameter {_describe(p)} removed or renamed")
        elif q.kind != p.kind:
            out.append(
                f"{where}: parameter {_describe(p)} changed from {p.kind} to {q.kind}"
            )
        elif p.has_default and not q.has_default:
            out.append(f"{where}: parameter {_describe(p)} lost its default")
    old_pos = [p.name for p in old if p.kind in POSITIONAL]
    new_pos = [p.name for p in new if p.kind in POSITIONAL]
    if new_pos[: len(old_pos)] != old_pos and all(n in new_pos for n in old_pos):
        out.append(
            f"{where}: positional parameters reordered, or one inserted before them"
        )
    for q in new:
        if q.name not in old_names and not q.has_default and q.kind not in VARIADIC:
            out.append(f"{where}: new required parameter {_describe(q)}")
    return out


def _compare_exports(
    label: str, old: dict[str, Export], new: dict[str, Export], changes: Changes
) -> None:
    for name, e in old.items():
        f = new.get(name)
        if f is None:
            changes.breaking.append(f"{label} {name} removed")
        elif f.kind != e.kind and "other" not in (e.kind, f.kind):
            changes.breaking.append(
                f"{label} {name} changed from a {e.kind} to a {f.kind}"
            )
        else:
            for member, sig in e.signatures.items():
                where = f"{name}()" if not member else f"{name}.{member}()"
                if member not in f.signatures:
                    if f.kind == e.kind:
                        changes.breaking.append(f"{where} removed")
                    continue
                changes.breaking += compare_signatures(where, sig, f.signatures[member])
    changes.added += [f"{label} {n}" for n in new if n not in old]


def _split_args(text: str) -> list[str]:
    """A schema's arguments, split at the top-level commas."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(text[start:i].strip())
            start = i + 1
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


def _parse_schema(schema: str) -> tuple[str, list[str], str] | None:
    """(name, arguments, return type) of `name(args) -> ret`, or None."""
    name, paren, rest = schema.partition("(")
    depth = 1
    for i, ch in enumerate(rest):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0:
            ret = rest[i + 1 :].strip()
            return name.strip(), _split_args(rest[:i]), ret.removeprefix("->").strip()
    return None


def schema_compatible(old: str, new: str) -> bool:
    """Whether callers of `old` still work with `new`: the same name and return
    type, the old arguments unchanged, and only optional arguments appended (or the
    `*` keyword-only marker)."""
    a, b = _parse_schema(old), _parse_schema(new)
    if a is None or b is None:
        return old == new
    (name_a, args_a, ret_a), (name_b, args_b, ret_b) = a, b
    if name_a != name_b or ret_a != ret_b or args_b[: len(args_a)] != args_a:
        return False
    return all(x == "*" or "=" in x for x in args_b[len(args_a) :])


def compare(old: Api, new: Api) -> Changes:
    changes = Changes()
    _compare_exports("function or class", old.exports, new.exports, changes)
    _compare_exports("layer", old.layers, new.layers, changes)
    for name, schema in old.ops.items():
        if name not in new.ops:
            changes.breaking.append(f"Torch op {name} removed")
        elif not schema_compatible(schema, new.ops[name]):
            changes.breaking.append(
                f"Torch op {name} changed: {schema} -> {new.ops[name]}"
            )
    changes.added += [f"Torch op {n}" for n in new.ops if n not in old.ops]
    return changes


# ---------------------------------------------------------------- the version rule


def version_findings(old: Api, new: Api, path: str = "") -> list[Finding]:
    """AGENTS.md's version rule between a kernel's base tree (`old`) and its pull
    request tree (`new`)."""
    out: list[Finding] = []
    if old.version is None or new.version is None:
        return out  # check_wrapping reports a missing or invalid version
    if new.version < old.version:
        out.append(
            Finding(
                "error",
                "version-decrease",
                f"version went down from {old.version} to {new.version}: "
                "users pin the Hub branch v<version>, so it may only go up",
                path,
            )
        )
        return out
    if new.version > old.version:
        return out  # bumped: nothing to check, whatever couldn't be read
    unreadable = [f"base: {p}" for p in old.unreadable] + [
        f"pull request: {p}" for p in new.unreadable
    ]
    if unreadable:
        out.append(
            Finding(
                "warning",
                "api-unreadable",
                "can't read the public API to check the version ("
                + "; ".join(unreadable)
                + "): check by hand whether it must be bumped (AGENTS.md, Kernel versions)",
                path,
            )
        )
        return out
    changes = compare(old, new)
    bump = f"bump version to {old.version + 1} in build.toml"
    if changes.breaking:
        out.append(
            Finding(
                "error",
                "version-bump",
                "the public API changed without a version bump; users on "
                f"v{old.version} would break. {bump}. Changes: "
                + "; ".join(changes.breaking),
                path,
            )
        )
    elif changes.added and not (old.exempt and new.exempt):
        out.append(
            Finding(
                "error",
                "version-bump",
                f"new public API without a version bump: older variants on v{old.version} "
                "aren't rebuilt, so they wouldn't have it (only [torch-noarch] and "
                f"stable-ABI kernels are exempt). {bump}. Added: "
                + "; ".join(changes.added),
                path,
            )
        )
    return out


# --------------------------------------------------------------- the base tree


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True)


def check_against_base(kernel_dir: Path, ref: str) -> list[Finding]:
    """version_findings between `kernel_dir` and the same kernel at git `ref`. None
    if the kernel is new (absent at `ref`); an error if `ref` can't be read."""
    kernel_dir = kernel_dir.resolve()
    top = _git(kernel_dir, "rev-parse", "--show-toplevel")
    if top.returncode:
        return [
            Finding("error", "api-base", f"{kernel_dir} is not in a git repository")
        ]
    repo = Path(top.stdout.decode().strip())
    rel = kernel_dir.relative_to(repo).as_posix()
    toml = str(check_wrapping.find_config_dir(kernel_dir) / "build.toml")
    if _git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode:
        return [
            Finding(
                "error",
                "api-base",
                f"can't read the base {ref!r} to compare the API (fetch it first)",
                toml,
            )
        ]
    if _git(repo, "cat-file", "-e", f"{ref}:{rel}").returncode:
        return []  # a new kernel: nothing to compare with
    archive = _git(repo, "archive", "--format=tar", ref, "--", rel)
    if archive.returncode:
        return [
            Finding(
                "error",
                "api-base",
                f"git archive {ref} {rel} failed: {archive.stderr.decode().strip()}",
                toml,
            )
        ]
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=BytesIO(archive.stdout)) as tar:
            tar.extractall(tmp, filter="data")
        old = read_api(Path(tmp) / rel)
    return version_findings(old, read_api(kernel_dir), toml)


# ------------------------------------------------------------------------- CLI


def _show(api: Api) -> str:
    lines = [f"version {api.version}" + (" (additions exempt)" if api.exempt else "")]
    for label, group in (("export", api.exports), ("layer", api.layers)):
        for name, e in group.items():
            if not e.signatures:
                lines.append(f"{label} {name} ({e.kind})")
            for member, sig in e.signatures.items():
                params = ", ".join(
                    f"{p.name}{'=…' if p.has_default else ''} [{p.kind}]" for p in sig
                )
                lines.append(
                    f"{label} {name}{'.' + member if member else ''}({params})"
                )
    lines += [f"op {schema}" for schema in api.ops.values()]
    lines += [f"unreadable: {p}" for p in api.unreadable]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show", help="print the public API read from a kernel").add_argument(
        "kernel", type=Path
    )
    chk = sub.add_parser("check", help="check the version rule against a git ref")
    chk.add_argument("kernel", type=Path)
    chk.add_argument("--base", required=True, help="git ref to compare with")
    args = ap.parse_args(argv)
    if args.cmd == "show":
        print(_show(read_api(args.kernel)))
        return 0
    findings = check_against_base(args.kernel, args.base)
    for f in findings:
        print(f"{f.level}: {f.code}: {f.message}")
    if not findings:
        print(f"{args.kernel}: version OK against {args.base}")
    return 1 if any(f.level == "error" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
