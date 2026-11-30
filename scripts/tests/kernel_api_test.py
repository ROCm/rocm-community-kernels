"""kernel_api.py: reading a kernel's public API, comparing two of them, and the
version rule from AGENTS.md ("Kernel versions")."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kernel_api  # noqa: E402
from kernel_api import Api, Export, Param  # noqa: E402

INIT = """\
from ._scale import scale

__all__ = ["scale"]
"""
SCALE = """\
import torch


def scale(x: torch.Tensor, factor: float) -> torch.Tensor:
    return x * factor
"""
BINDING = """\
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("scale(Tensor! out, Tensor input, "
          "float factor) -> ()");
  ops.impl("scale", torch::kCUDA, &scale);
}
"""


def write_kernel(
    root: Path,
    name: str = "my-kernel",
    version: int = 1,
    framework: str = "torch-noarch",
    files: dict | None = None,
) -> Path:
    """A kernel directory: build.toml plus torch-ext/<package>/ files."""
    k = root / name
    pkg = k / "torch-ext" / name.replace("-", "_")
    pkg.mkdir(parents=True, exist_ok=True)
    section = {
        "torch-noarch": '[torch-noarch]\nrocm_archs = ["gfx950"]\n',
        "torch": '[torch]\nsrc = ["torch-ext/torch_binding.cpp"]\n',
        "stable": '[torch]\nsrc = ["torch-ext/torch_binding.cpp"]\n\n'
        '[torch.stable-abi]\nrocm = "2.10"\n',
    }[framework]
    (k / "build.toml").write_text(
        f'[general]\nname = "{name}"\nversion = {version}\n\n{section}'
    )
    for rel, text in (
        {"__init__.py": INIT, "_scale.py": SCALE} | (files or {})
    ).items():
        target = (
            (k / "torch-ext" / rel[len("ext/") :])
            if rel.startswith("ext/")
            else pkg / rel
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    return k


def sig(*params: str) -> tuple:
    """'x', 'factor=' (default), '*args', 'k:' (keyword-only), 'k:=' ..."""
    out = []
    for p in params:
        if p.startswith("**"):
            out.append(Param(p[2:], "VAR_KEYWORD", False))
        elif p.startswith("*"):
            out.append(Param(p[1:], "VAR_POSITIONAL", False))
        elif ":" in p:
            out.append(Param(p.split(":")[0], "KEYWORD_ONLY", p.endswith("=")))
        else:
            out.append(Param(p.rstrip("="), "POSITIONAL_OR_KEYWORD", p.endswith("=")))
    return tuple(out)


def api(version=1, exempt=False, **functions) -> Api:
    return Api(
        exports={n: Export("function", {"": s}) for n, s in functions.items()},
        version=version,
        exempt=exempt,
    )


# --------------------------------------------------------------------- reading


def test_reads_exports_through_relative_imports(tmp_path):
    a = kernel_api.read_api(write_kernel(tmp_path))
    assert a.version == 1 and a.exempt and not a.unreadable
    assert a.exports["scale"].signatures[""] == sig("x", "factor")


def test_without_all_takes_public_names(tmp_path):
    init = "from ._scale import scale\nfrom ._scale import _private\n\ndef helper(a, b=1):\n    pass\n"
    a = kernel_api.read_api(write_kernel(tmp_path, files={"__init__.py": init}))
    assert sorted(a.exports) == ["helper", "scale"]
    assert a.exports["helper"].signatures[""] == sig("a", "b=")


@pytest.mark.parametrize(
    "init, why",
    [
        ("__all__ = sorted(['scale'])\n", "__all__ is computed"),
        ("from ._scale import *\n", "import *"),
        ("def broken(:\n", "SyntaxError"),
    ],
)
def test_unreadable(tmp_path, init, why):
    a = kernel_api.read_api(write_kernel(tmp_path, files={"__init__.py": init}))
    assert any(why in p for p in a.unreadable), a.unreadable


def test_reads_layers_classes_and_ops(tmp_path):
    files = {
        "__init__.py": INIT + "from . import layers\n",
        "layers.py": "class Scale:\n    def forward(self, x, factor=2.0):\n        pass\n\n"
        "class _Hidden:\n    pass\n",
        "ext/torch_binding.cpp": BINDING,
    }
    a = kernel_api.read_api(write_kernel(tmp_path, framework="torch", files=files))
    assert a.layers["Scale"].signatures["forward"] == sig("x", "factor=")
    assert "_Hidden" not in a.layers
    assert a.ops == {"scale": "scale(Tensor! out, Tensor input, float factor) -> ()"}
    assert not a.exempt  # [torch] without the stable ABI


def test_stable_abi_is_exempt(tmp_path):
    assert kernel_api.read_api(write_kernel(tmp_path, framework="stable")).exempt


# ------------------------------------------------------------------- comparing


@pytest.mark.parametrize(
    "old, new, breaking",
    [
        (sig("x", "factor"), sig("x", "factor"), []),
        (sig("x", "factor"), sig("x", "factor", "out="), []),  # optional appended
        (sig("x", "factor"), sig("x", "factor", "out:="), []),  # optional keyword-only
        (sig("x", "factor"), sig("x"), ["removed or renamed"]),
        (sig("x", "factor"), sig("x", "scale"), ["removed or renamed", "new required"]),
        (sig("x", "factor"), sig("x", "factor", "out"), ["new required"]),
        (sig("x", "factor="), sig("x", "factor"), ["lost its default"]),
        (sig("x", "factor"), sig("factor", "x"), ["reordered"]),
        (sig("x", "factor"), sig("x", "out=", "factor"), ["reordered"]),
        (sig("x", "factor"), sig("x", "factor:"), ["changed from"]),
        (sig("x", "*args"), sig("x"), ["removed or renamed"]),
    ],
)
def test_compare_signatures(old, new, breaking):
    found = kernel_api.compare_signatures("scale()", old, new)
    assert len(found) == len(breaking), found
    for msg, want in zip(found, breaking):
        assert want in msg


def test_compare_exports_and_ops():
    old = api(scale=sig("x"), keep=sig("y"))
    new = api(keep=sig("y"), extra=sig("z"))
    changes = kernel_api.compare(old, new)
    assert changes.breaking == ["function or class scale removed"]
    assert changes.added == ["function or class extra"]
    old.ops, new.ops = {"a": "a(Tensor x) -> ()", "b": "b() -> ()"}, {
        "a": "a(Tensor x, int n) -> ()",
        "c": "c() -> ()",
    }
    changes = kernel_api.compare(old, new)
    assert "Torch op a changed: a(Tensor x) -> () -> a(Tensor x, int n) -> ()" in (
        changes.breaking
    )
    assert "Torch op b removed" in changes.breaking
    assert "Torch op c" in changes.added


def test_compare_layer_forward():
    old, new = Api(), Api()
    old.layers = {"Scale": Export("class", {"forward": sig("x", "factor")})}
    new.layers = {"Scale": Export("class", {"forward": sig("x")})}
    assert kernel_api.compare(old, new).breaking == [
        'Scale.forward(): parameter "factor" removed or renamed'
    ]


# ---------------------------------------------------------------- the version rule


def codes(findings):
    return [(f.level, f.code) for f in findings]


def test_breaking_change_needs_a_bump():
    old, new = api(scale=sig("x", "factor")), api(scale=sig("x"))
    (f,) = kernel_api.version_findings(old, new)
    assert (f.level, f.code) == ("error", "version-bump")
    assert "bump version to 2" in f.message and '"factor" removed' in f.message
    new.version = 2
    assert kernel_api.version_findings(old, new) == []


def test_additions_need_a_bump_unless_exempt():
    old, new = api(scale=sig("x")), api(scale=sig("x"), extra=sig("y"))
    assert codes(kernel_api.version_findings(old, new)) == [("error", "version-bump")]
    old.exempt = new.exempt = True  # [torch-noarch] or stable ABI on both sides
    assert kernel_api.version_findings(old, new) == []
    old.exempt = False  # becoming stable-ABI in the same change isn't enough
    assert codes(kernel_api.version_findings(old, new)) == [("error", "version-bump")]


def test_compatible_change_needs_no_bump():
    old, new = api(scale=sig("x")), api(scale=sig("x", "out="))
    assert kernel_api.version_findings(old, new) == []


def test_version_may_not_go_down():
    old, new = api(version=3, scale=sig("x")), api(version=2, scale=sig("x"))
    assert codes(kernel_api.version_findings(old, new)) == [
        ("error", "version-decrease")
    ]


def test_unreadable_api_is_a_warning():
    old, new = api(scale=sig("x")), api()
    new.unreadable = ["__init__.py: __all__ is computed"]
    (f,) = kernel_api.version_findings(old, new)
    assert (f.level, f.code) == ("warning", "api-unreadable")
    assert "pull request: __init__.py" in f.message


# --------------------------------------------------------------- the base tree


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "ci@example.com")
    git(tmp_path, "config", "user.name", "ci")
    write_kernel(tmp_path)
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "base")
    return tmp_path


def test_check_against_base(repo, capsys):
    k = repo / "my-kernel"
    assert kernel_api.check_against_base(k, "main") == []
    (k / "torch-ext" / "my_kernel" / "_scale.py").write_text(
        SCALE.replace("x: torch.Tensor, factor: float", "x: torch.Tensor")
    )
    (f,) = kernel_api.check_against_base(k, "main")
    assert f.code == "version-bump" and f.path.endswith("my-kernel/build.toml")
    assert kernel_api.main(["check", str(k), "--base", "main"]) == 1
    (k / "build.toml").write_text(
        (k / "build.toml").read_text().replace("version = 1", "version = 2")
    )
    assert kernel_api.check_against_base(k, "main") == []
    assert kernel_api.main(["check", str(k), "--base", "main"]) == 0
    assert "version OK against main" in capsys.readouterr().out


def test_new_kernel_and_bad_base(repo):
    new = write_kernel(repo, name="brand-new")
    assert kernel_api.check_against_base(new, "main") == []  # nothing to compare
    (f,) = kernel_api.check_against_base(repo / "my-kernel", "no-such-ref")
    assert (f.level, f.code) == ("error", "api-base")


# ------------------------------------------------- fixes from review (PR #13)


def test_relative_kernel_path(tmp_path, monkeypatch):
    """A relative path reads the same API as an absolute one."""
    files = {"layers.py": "class Scale:\n    def forward(self, x):\n        pass\n"}
    write_kernel(tmp_path, files=files)
    monkeypatch.chdir(tmp_path)
    a = kernel_api.read_api(Path("my-kernel"))
    assert a.exports["scale"].signatures[""] == sig("x", "factor")
    assert a.layers["Scale"].signatures["forward"] == sig("x")


def test_last_binding_wins(tmp_path):
    """As in Python: a wrapper defined after an import of the same name is the API."""
    init = 'from ._scale import scale\n\n\ndef scale(x, factor=1.0):\n    pass\n\n__all__ = ["scale"]\n'
    a = kernel_api.read_api(write_kernel(tmp_path, files={"__init__.py": init}))
    assert a.exports["scale"].signatures[""] == sig("x", "factor=")


@pytest.mark.parametrize(
    "new, compatible",
    [
        ("gemm(Tensor a, Tensor b) -> Tensor", True),
        ("gemm(Tensor a, Tensor b, Tensor? bias=None) -> Tensor", True),
        ("gemm(Tensor a, Tensor b, *, int[2] tile=[1, 1]) -> Tensor", True),
        ("gemm(Tensor a, Tensor b, Tensor bias) -> Tensor", False),  # required
        ("gemm(Tensor a, Tensor? bias=None, Tensor b) -> Tensor", False),  # inserted
        ("gemm(Tensor a, Tensor(a!) b) -> Tensor", False),  # argument changed
        ("gemm(Tensor a, Tensor b) -> ()", False),  # return changed
        ("gemm2(Tensor a, Tensor b) -> Tensor", False),
    ],
)
def test_op_schema_compatibility(new, compatible):
    old = "gemm(Tensor a, Tensor b) -> Tensor"
    assert kernel_api.schema_compatible(old, new) is compatible
    a, b = Api(ops={"gemm": old}), Api(ops={"gemm": new})
    assert (kernel_api.compare(a, b).breaking == []) is compatible


def test_bump_needs_no_hand_check_even_if_unreadable():
    old, new = api(scale=sig("x")), api(version=2)
    new.unreadable = ["__init__.py: __all__ is computed"]
    assert kernel_api.version_findings(old, new) == []
