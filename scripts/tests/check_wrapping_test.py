import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_wrapping  # noqa: E402
from flake_fixtures import (  # noqa: E402
    KERNEL_BUILDER_REV,
    TEMPLATE_FLAKE,
    kernel_lock,
    upstream_lock,
)

BUILD_TOML = """\
[general]
name = "demo-kernel"
version = 1
edition = 6
license = "Apache-2.0"
backends = ["rocm"]

[general.hub]
repo-id = "rocm-community/demo-kernel"

[torch]
src = ["torch-ext/torch_binding.cpp"]

[kernel.demo_rocm]
language = "cpp-rocm"
depends = ["torch"]
rocm-archs = ["gfx950"]
src = ["demo/kernel.hip"]
"""

TEST = """\
import kernels
import pytest

demo = kernels.get_kernel("rocm-community/demo-kernel", version=1)


@pytest.mark.kernels_ci
def test_demo():
    assert demo is not None
"""


def edit_lock(k: Path, edit):
    lock = json.loads((k / "flake.lock").read_text())
    edit(lock["nodes"])
    (k / "flake.lock").write_text(json.dumps(lock))


def make_kernel(
    root: Path,
    toml=BUILD_TOML,
    init="from ._ops import ops\n",
    binding=None,
    test=TEST,
    name="demo-kernel",
):
    k = root / name
    (k / "torch-ext" / "demo_kernel").mkdir(parents=True)
    (k / "tests").mkdir()
    (k / "flake.nix").write_text(TEMPLATE_FLAKE)
    (k / "flake.lock").write_text(json.dumps(kernel_lock()))
    (k / "build.toml").write_text(toml)
    (k / "README.md").write_text("# demo\n")
    (k / "CARD.md").write_text("# demo\n\nThis kernel is not supported by AMD.\n")
    (k / "torch-ext" / "demo_kernel" / "__init__.py").write_text(init)
    (k / "torch-ext" / "torch_binding.cpp").write_text(
        binding
        or "TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {}\nREGISTER_EXTENSION(TORCH_EXTENSION_NAME)\n"
    )
    (k / "tests" / "test_demo.py").write_text(test)
    return k


def codes(findings, level="error"):
    return {f.code for f in findings if f.level == level}


def test_good_kernel_passes(tmp_path):
    info, findings = check_wrapping.check_kernel(make_kernel(tmp_path), community=True)
    assert codes(findings) == set()
    assert (
        info.repo_id == "rocm-community/demo-kernel"
        and info.version == 1
        and info.framework == "torch"
    )


def test_absolute_self_import(tmp_path):
    _, f = check_wrapping.check_kernel(
        make_kernel(tmp_path, init="from demo_kernel._ops import ops\n")
    )
    assert "absolute-import" in codes(f)


@pytest.mark.parametrize(
    "binding",
    ["TORCH_LIBRARY(demo, m) {}\n", "STABLE_TORCH_LIBRARY_IMPL(demo, CUDA, m) {}\n"],
)
def test_fixed_cpp_namespace(tmp_path, binding):
    _, f = check_wrapping.check_kernel(make_kernel(tmp_path, binding=binding))
    assert "op-namespace" in codes(f)


def test_fixed_python_namespace(tmp_path):
    init = 'import torch\n@torch.library.custom_op("demo::op", mutates_args=())\ndef op(x): ...\n'
    _, f = check_wrapping.check_kernel(make_kernel(tmp_path, init=init))
    assert "op-namespace" in codes(f)


def test_missing_repo_id_and_bad_version(tmp_path):
    toml = BUILD_TOML.replace('repo-id = "rocm-community/demo-kernel"', "").replace(
        "version = 1", 'version = "1"'
    )
    _, f = check_wrapping.check_kernel(make_kernel(tmp_path, toml=toml))
    assert {"repo-id", "version"} <= codes(f)


def test_compiled_rocm_needs_archs(tmp_path):
    toml = BUILD_TOML.replace('rocm-archs = ["gfx950"]\n', "")
    _, f = check_wrapping.check_kernel(make_kernel(tmp_path, toml=toml))
    assert "rocm-archs" in codes(f)


def test_tests_must_use_get_kernel_and_kernels_ci(tmp_path):
    _, f = check_wrapping.check_kernel(
        make_kernel(tmp_path, test="import demo_kernel\n\ndef test_x():\n    pass\n")
    )
    assert {"tests-get-kernel", "tests-kernels-ci"} <= codes(f)
    assert "tests-direct-import" in codes(f, "warning")


def test_community_rules(tmp_path, monkeypatch):
    toml = BUILD_TOML.replace("rocm-community/demo-kernel", "amd/aiter-demo").replace(
        '"demo-kernel"', '"aiter-demo"'
    )
    k = make_kernel(tmp_path, toml=toml, name="aiter-demo")
    (k / "torch-ext" / "demo_kernel").rename(k / "torch-ext" / "aiter_demo")
    rules = {**check_wrapping.COMMUNITY_DEFAULTS, "amd-kernel-prefixes": []}
    monkeypatch.setattr(check_wrapping, "load_community_rules", lambda: rules)
    _, f = check_wrapping.check_kernel(k, community=True)
    assert {"reserved-name", "reserved-org"} <= codes(f)
    _, f = check_wrapping.check_kernel(k, community=False)
    assert not ({"reserved-name", "reserved-org"} & codes(f))


def test_amd_kernels(tmp_path, monkeypatch):
    """AMD's AITER kernels (amd-kernel-prefixes) may use the reserved name, publish to AMD's
    organisation (amd-hub-org), carry PROVENANCE.json, and point to AITER's support on their card
    (never the community "not supported by AMD" notice)."""
    rules = {**check_wrapping.COMMUNITY_DEFAULTS, "amd-kernel-prefixes": ["aiter-"]}
    monkeypatch.setattr(check_wrapping, "load_community_rules", lambda: rules)
    toml = BUILD_TOML.replace("rocm-community/demo-kernel", "amd/aiter-demo").replace(
        '"demo-kernel"', '"aiter-demo"'
    )
    k = make_kernel(tmp_path, toml=toml, name="aiter-demo")
    (k / "torch-ext" / "demo_kernel").rename(k / "torch-ext" / "aiter_demo")
    _, f = check_wrapping.check_kernel(k, community=True)
    assert "amd-provenance" in codes(f) and "reserved-name" not in codes(f)
    (k / "PROVENANCE.json").write_text("{}\n")
    _, f = check_wrapping.check_kernel(k, community=True)
    assert codes(f) == {
        "card-notice"
    }  # the community card: AMD's says where AITER support is
    (k / "CARD.md").write_text(
        "# demo\n\nReport problems at https://github.com/ROCm/aiter/issues.\n"
    )
    _, f = check_wrapping.check_kernel(k, community=True)
    assert codes(f) == set()
    # Both notices: still wrong, the card can't also say "not supported by AMD".
    (k / "CARD.md").write_text(
        "# demo\n\nNot supported by AMD. https://github.com/ROCm/aiter/issues\n"
    )
    _, f = check_wrapping.check_kernel(k, community=True)
    assert codes(f) == {"card-notice"}
    (k / "CARD.md").write_text("https://github.com/ROCm/aiter/issues\n")
    # In the community organisation: wrong for an AMD kernel.
    (k / "build.toml").write_text(
        toml.replace("amd/aiter-demo", "rocm-community/aiter-demo")
    )
    _, f = check_wrapping.check_kernel(k, community=True)
    assert codes(f) == {"community-org"}
    # Not an AMD kernel: the prefix and the organisation stay reserved.
    rules["amd-kernel-prefixes"] = []
    (k / "build.toml").write_text(toml)
    _, f = check_wrapping.check_kernel(k, community=True)
    assert {"reserved-name", "reserved-org"} <= codes(f)


def test_community_org_and_name(tmp_path):
    k = make_kernel(
        tmp_path,
        toml=BUILD_TOML.replace("rocm-community/demo-kernel", "someone/other-name"),
    )
    _, f = check_wrapping.check_kernel(k, community=True)
    assert {"community-org", "repo-name"} <= codes(f)
    _, f = check_wrapping.check_kernel(k, community=False)
    assert not ({"community-org", "repo-name"} & codes(f))


def test_archs_must_include_a_ci_gpu(tmp_path, monkeypatch):
    toml = BUILD_TOML.replace('["gfx950"]', '["gfx1201"]')
    _, f = check_wrapping.check_kernel(make_kernel(tmp_path, toml=toml), community=True)
    assert "ci-arch" in codes(f)
    # Any GPU CI has a runner for will do: gfx950 isn't required.
    rules = {**check_wrapping.COMMUNITY_DEFAULTS, "ci-runners": {"gfx942": "r"}}
    monkeypatch.setattr(check_wrapping, "load_community_rules", lambda: rules)
    toml = BUILD_TOML.replace('["gfx950"]', '["gfx942"]')
    k = make_kernel(tmp_path / "mi300", toml=toml)
    _, f = check_wrapping.check_kernel(k, community=True)
    assert "ci-arch" not in codes(f)


def test_noarch_must_list_its_gpus(tmp_path):
    """Community kernels list their supported GPUs, Triton (noarch) ones included."""
    toml = BUILD_TOML.split("[torch]")[0] + "[torch-noarch]\n\n[kernel]\n"
    k = make_kernel(tmp_path, toml=toml)
    _, f = check_wrapping.check_kernel(k, community=True)
    assert "rocm-archs" in codes(f)
    _, f = check_wrapping.check_kernel(k, community=False)
    assert "rocm-archs" not in codes(f) and "rocm-archs" in codes(f, "warning")
    listed = toml.replace(
        "[torch-noarch]\n", '[torch-noarch]\nrocm_archs = ["gfx950"]\n'
    )
    info, f = check_wrapping.check_kernel(
        make_kernel(tmp_path / "b", toml=listed), community=True
    )
    assert not {"rocm-archs", "ci-arch", "noarch-archs-key"} & codes(f)
    assert info.rocm_archs == ["gfx950"]


def test_noarch_archs_key(tmp_path):
    """kernel-builder reads rocm_archs in [torch-noarch]: rocm-archs fails its
    check-config, so it's an error in every mode, with the fix in the message."""
    toml = BUILD_TOML.split("[torch]")[0] + '[torch-noarch]\nrocm-archs = ["gfx950"]\n'
    k = make_kernel(tmp_path, toml=toml + "\n[kernel]\n")
    for community in (True, False):
        _, f = check_wrapping.check_kernel(k, community=community)
        assert "noarch-archs-key" in codes(f)
    msg = next(x.message for x in f if x.code == "noarch-archs-key")
    assert 'rocm_archs = ["gfx950"]' in msg


def test_card_needs_notice(tmp_path):
    k = make_kernel(tmp_path)
    (k / "CARD.md").write_text("# demo\n")  # CARD.md takes precedence over README.md
    _, f = check_wrapping.check_kernel(k, community=True)
    assert "card-notice" in codes(f)
    assert "license-file" in codes(f, "warning")


def _replace(path: Path, old: str, new: str):
    text = path.read_text()
    assert old in text, (path, old)
    path.write_text(text.replace(old, new))


def _rmtree(path: Path):
    import shutil

    shutil.rmtree(path)


AITER_SUBMODULE = (
    '[submodule "third_party/aiter"]\n'
    "\tpath = third_party/aiter\n"
    "\turl = https://github.com/ROCm/aiter\n"
)

# Break one thing in an otherwise good kernel; the matching finding must fire.
BREAKAGES = {
    "flake": (lambda k: (k / "flake.nix").unlink(), "error"),
    "flake-lock": (lambda k: (k / "flake.lock").unlink(), "error"),
    "flake-lock-unparseable": (
        lambda k: (k / "flake.lock").write_text("{"),
        "error",
    ),
    "flake-lock-malformed-node": (
        lambda k: edit_lock(k, lambda n: n["kernels"].update(locked="x", inputs="y")),
        "error",
    ),
    # a second input next to kernel-builder
    "flake-inputs": (
        lambda k: edit_lock(
            k,
            lambda n: n.update(extra={"locked": n["nixpkgs"]["locked"]})
            or n["root"]["inputs"].update(extra="extra"),
        ),
        "error",
    ),
    # kernel-builder at a commit upstream doesn't have: a fork's, served under its name
    "flake-pin": (
        lambda k: edit_lock(k, lambda n: n["kernels"]["locked"].update(rev="f" * 40)),
        "error",
    ),
    # kernel-builder from another server
    "flake-pin-builder-host": (
        lambda k: edit_lock(
            k, lambda n: n["kernels"]["locked"].update(host="x.example")
        ),
        "error",
    ),
    # one of kernel-builder's inputs from another server
    "flake-pin-host": (
        lambda k: edit_lock(
            k, lambda n: n["nixpkgs"]["locked"].update(host="x.example")
        ),
        "error",
    ),
    # one of kernel-builder's inputs overridden
    "flake-pin-override": (
        lambda k: edit_lock(
            k,
            lambda n: n["nixpkgs"].update(
                locked={**n["nixpkgs"]["locked"], "owner": "someone"}
            ),
        ),
        "error",
    ),
    # locked from another reference than flake.nix's: Nix would re-lock it
    "flake-lock-stale": (
        lambda k: edit_lock(k, lambda n: n["kernels"]["original"].update(ref="main")),
        "error",
    ),
    # a toolchain fetched in flake.nix, outside flake.lock
    "flake-nix": (
        lambda k: _replace(
            k / "flake.nix",
            "inherit self;",
            'inherit self;\n      x = builtins.fetchTarball "https://x.example/t.tgz";',
        ),
        "error",
    ),
    "flake-nix-interpolation": (
        lambda k: _replace(
            k / "flake.nix",
            'description = "',
            'description = "${builtins.readFile /etc/hostname}',
        ),
        "error",
    ),
    "flake-nix-url": (
        lambda k: _replace(k / "flake.nix", "github:huggingface/", "github:someone/"),
        "error",
    ),
    # the repository's URL in a comment, another one in the code
    "flake-nix-url-in-comment": (
        lambda k: _replace(
            k / "flake.nix", "github:huggingface/kernels/", "github:x/y/"
        )
        or _replace(
            k / "flake.nix",
            "  inputs = {\n",
            '  /*\n  kernel-builder.url = "github:huggingface/kernels/torch-2.15.0-final";\n'
            "  */\n  inputs = {\n",
        ),
        "error",
    ),
    "build-toml": (lambda k: (k / "build.toml").unlink(), "error"),
    "build-toml-unparseable": (
        lambda k: (k / "build.toml").write_text("[general\n"),
        "error",
    ),
    "general-name": (
        lambda k: _replace(k / "build.toml", 'name = "demo-kernel"\n', ""),
        "error",
    ),
    "edition": (lambda k: _replace(k / "build.toml", "edition = 6\n", ""), "warning"),
    "license": (
        lambda k: _replace(k / "build.toml", 'license = "Apache-2.0"\n', ""),
        "error",
    ),
    "framework": (
        lambda k: _replace(
            k / "build.toml", '[torch]\nsrc = ["torch-ext/torch_binding.cpp"]\n', ""
        ),
        "error",
    ),
    "framework-two": (
        lambda k: (k / "build.toml").write_text(
            (k / "build.toml").read_text() + "\n[torch-noarch]\n"
        ),
        "error",
    ),
    "rocm-kernel": (
        lambda k: _replace(k / "build.toml", '"cpp-rocm"', '"cpp-cuda"'),
        "error",
    ),
    "package": (
        lambda k: (k / "torch-ext" / "demo_kernel" / "__init__.py").unlink(),
        "error",
    ),
    "syntax": (
        lambda k: (k / "torch-ext" / "demo_kernel" / "__init__.py").write_text(
            "def (:\n"
        ),
        "error",
    ),
    "tests": (lambda k: _rmtree(k / "tests"), "error"),
    "card": (
        lambda k: (k / "README.md").unlink() or (k / "CARD.md").unlink(),
        "warning",
    ),
    "aiter-code-submodule": (
        lambda k: (k / ".gitmodules").write_text(AITER_SUBMODULE)
        or (k / "third_party" / "aiter").mkdir(parents=True),
        "error",
    ),
    "aiter-code-vendored": (
        lambda k: (k / "third_party" / "aiter" / "aiter" / "jit").mkdir(parents=True),
        "error",
    ),
    # Mentions in comments don't count: the code must call or mark.
    "tests-kernels-ci-comment-only": (
        lambda k: (k / "tests" / "test_demo.py").write_text(
            TEST.replace("@pytest.mark.kernels_ci\n", "# kernels_ci: not marked\n")
        ),
        "error",
    ),
    "tests-get-kernel-comment-only": (
        lambda k: (k / "tests" / "test_demo.py").write_text(
            TEST.replace(
                'demo = kernels.get_kernel("rocm-community/demo-kernel", version=1)',
                '# demo = kernels.get_kernel("rocm-community/demo-kernel", version=1)\n'
                "demo = None",
            )
        ),
        "error",
    ),
}
EXPECTED_CODE = {
    "flake-lock-unparseable": "flake-lock",
    "flake-lock-malformed-node": "flake-lock",
    "flake-pin-builder-host": "flake-pin",
    "flake-pin-host": "flake-pin",
    "flake-pin-override": "flake-pin",
    "flake-lock-stale": "flake-lock",
    "flake-nix-interpolation": "flake-nix",
    "flake-nix-url": "flake-nix",
    "flake-nix-url-in-comment": "flake-nix",
    "build-toml-unparseable": "build-toml",
    "framework-two": "framework",
    "aiter-code-submodule": "aiter-code",
    "aiter-code-vendored": "aiter-code",
    "tests-kernels-ci-comment-only": "tests-kernels-ci",
    "tests-get-kernel-comment-only": "tests-get-kernel",
}


@pytest.mark.parametrize("case", sorted(BREAKAGES))
def test_each_rule_catches_its_breakage(tmp_path, case):
    breakage, level = BREAKAGES[case]
    k = make_kernel(tmp_path)
    breakage(k)
    _, findings = check_wrapping.check_kernel(k, community=True)
    code = EXPECTED_CODE.get(case, case)
    assert code in codes(findings, level), sorted((f.level, f.code) for f in findings)


def test_unsafe_directory_name(tmp_path):
    _, f = check_wrapping.check_kernel(make_kernel(tmp_path, name="demo kernel"))
    assert "name" in codes(f)


def test_requires_rocm_backend(tmp_path):
    _, f = check_wrapping.check_kernel(
        make_kernel(tmp_path, toml=BUILD_TOML.replace('["rocm"]', '["cuda"]'))
    )
    assert "backends" in codes(f)


def test_community_kernel_without_a_card(tmp_path):
    """The card notice is a community rule: no card at all is an error, not only the
    Hub-page warning HF-only mode gives."""
    k = make_kernel(tmp_path)
    (k / "README.md").unlink()
    (k / "CARD.md").unlink(missing_ok=True)
    _, findings = check_wrapping.check_kernel(k, community=True)
    assert "card-notice" in codes(findings, "error")
    _, findings = check_wrapping.check_kernel(k, community=False)
    assert "card-notice" not in codes(findings) and "card" in codes(findings, "warning")


def test_community_notice_must_be_in_card_md(tmp_path):
    """Only CARD.md becomes the Hub page: a notice in README.md alone doesn't count."""
    k = make_kernel(tmp_path)
    (k / "CARD.md").unlink()
    (k / "README.md").write_text("# demo\n\nThis kernel is not supported by AMD.\n")
    _, findings = check_wrapping.check_kernel(k, community=True)
    assert "card-notice" in codes(findings, "error")


def test_hf_card_warning_ignores_readme(tmp_path):
    """HF-only mode too: a README.md alone never reaches the Hub."""
    k = make_kernel(tmp_path)
    (k / "CARD.md").unlink()
    _, findings = check_wrapping.check_kernel(k, community=False)
    assert "card" in codes(findings, "warning")


def test_card_is_next_to_build_toml(tmp_path):
    """With build.toml in src/, CARD.md must be there too: kernel-builder's fill-card
    reads it next to build.toml, so a top-level CARD.md would publish no card."""
    k = make_kernel(tmp_path)
    (k / "src").mkdir()
    for part in ("build.toml", "torch-ext", "tests"):
        (k / part).rename(k / "src" / part)
    _, findings = check_wrapping.check_kernel(k, community=True)
    assert "card-notice" in codes(findings)
    _, findings = check_wrapping.check_kernel(k, community=False)
    assert "card" in codes(findings, "warning")
    (k / "CARD.md").rename(k / "src" / "CARD.md")
    for community in (True, False):
        _, findings = check_wrapping.check_kernel(k, community=community)
        found = codes(findings) | codes(findings, "warning")
        assert not {"card-notice", "card"} & found


def test_flake_rules_are_community_rules(tmp_path):
    k = make_kernel(tmp_path)
    (k / "flake.lock").unlink()
    (k / "flake.nix").write_text("{}\n")
    _, findings = check_wrapping.check_kernel(k, community=False)
    assert not {"flake-lock", "flake-inputs", "flake-pin", "flake-nix"} & codes(
        findings
    )


def test_flake_nix_may_differ_in_comments_and_description(tmp_path):
    """Generated kernels (aiter-port) carry a comment and their own description."""
    k = make_kernel(tmp_path)
    _replace(k / "flake.nix", "{\n", "{\n  # Generated. Do not edit.\n")
    _replace(k / "flake.nix", "community kernel", "kernel (from # somewhere)")
    _, findings = check_wrapping.check_kernel(k, community=True)
    assert codes(findings) == set()


def test_template_flake_passes():
    """The template's flake.nix has the shape the check wants, with a URL it accepts."""
    assert check_wrapping._flake_shape(TEMPLATE_FLAKE) == check_wrapping.FLAKE_SHAPE
    url = check_wrapping._flake_url(TEMPLATE_FLAKE, "kernel-builder")
    assert url and url.startswith("github:huggingface/kernels")


def test_each_kernel_locks_its_own_kernel_builder(tmp_path, github):
    """Any commit of upstream's kernel-builder will do, with what it brings locked
    as its own flake.lock locks it: kernels move when their maintainers re-lock
    them, not with the repository. As generated kernels lock it, from main too."""
    rev = "a" * 40
    github.genuine[rev] = upstream_lock()
    k = make_kernel(tmp_path)
    _replace(
        k / "flake.nix",
        "github:huggingface/kernels/torch-2.15.0-final",
        "github:huggingface/kernels",
    )

    def relock(nodes):
        nodes["kernels"]["locked"]["rev"] = rev
        nodes["kernels"]["original"].pop("ref")

    edit_lock(k, relock)
    _, findings = check_wrapping.check_kernel(k, community=True)
    assert codes(findings) == set()
    assert f"compare/{rev}...main" in github.calls
    # ... but what it brings must be what that commit's own flake.lock locks
    github.genuine[rev]["nodes"]["nixpkgs"]["locked"]["rev"] = "b" * 40
    _, findings = check_wrapping.check_kernel(k, community=True)
    assert "flake-pin" in codes(findings)


def test_kernel_builder_from_its_branch_or_tag(tmp_path, github, monkeypatch):
    """A commit off upstream's main counts when the kernel locks it from an upstream
    branch or tag that has it (the template's torch-2.15.0-final)."""
    calls = []

    def answer(path, raw=False):
        calls.append(path)
        if path == f"compare/{KERNEL_BUILDER_REV}...main":
            return '{"behind_by": 2}'  # not in main's history
        return github(path, raw)

    monkeypatch.setattr(check_wrapping, "_kernel_builder_api", answer)
    _, findings = check_wrapping.check_kernel(make_kernel(tmp_path), community=True)
    assert codes(findings) == set()
    assert f"compare/{KERNEL_BUILDER_REV}...torch-2.15.0-final" in calls


def test_unreachable_github_fails_only_in_ci(tmp_path, github, monkeypatch):
    k = make_kernel(tmp_path)
    github.down = True
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    _, findings = check_wrapping.check_kernel(k, community=True)
    assert codes(findings) == set() and "flake-pin" in codes(findings, "warning")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    _, findings = check_wrapping.check_kernel(k, community=True)
    assert "flake-pin" in codes(findings)


@pytest.mark.parametrize(
    "ref",
    [
        "f" * 40,  # the fork's commit itself: compared with itself, it's "identical"
        "refs/pull/1/head",  # a pull request's ref lives upstream, but anyone makes one
        "someones-branch",  # not upstream's
    ],
)
def test_locked_from_name_must_be_an_upstream_branch_or_tag(
    tmp_path, monkeypatch, github, ref
):
    """A fork's commit can't pass by naming itself, or a pull request, as the branch it
    was locked from: GitHub's compare would say every base contains it."""
    fork = "f" * 40
    k = make_kernel(tmp_path)
    _replace(k / "flake.nix", "torch-2.15.0-final", ref)

    def relock(nodes):
        nodes["kernels"]["locked"]["rev"] = fork
        nodes["kernels"]["original"]["ref"] = ref

    edit_lock(k, relock)

    def answer(path, raw=False):  # the worst case: every non-main base "has" it
        if path.startswith(f"compare/{fork}...") and not path.endswith("...main"):
            return '{"behind_by": 0}'
        return github(path, raw)

    monkeypatch.setattr(check_wrapping, "_kernel_builder_api", answer)
    _, findings = check_wrapping.check_kernel(k, community=True)
    assert "flake-pin" in codes(findings)
    assert not any(c.startswith(f"compare/{fork}...{ref}") for c in github.calls)
