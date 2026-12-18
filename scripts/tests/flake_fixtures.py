"""A kernel flake for the tests, and a stand-in for GitHub that check_wrapping.py asks
about kernel-builder commits (conftest.py puts it in place for every test)."""

import copy
import json
import urllib.error
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_FLAKE = (
    REPO_ROOT / ".claude/skills/add-community-kernel/templates/common/flake.nix"
).read_text()


def _repo_lock() -> dict:
    return json.loads((REPO_ROOT / "flake.lock").read_text())


def _reachable(nodes: dict, start: str) -> set[str]:
    keep, todo = set(), [start]
    while todo:
        name = todo.pop()
        if name not in keep:
            keep.add(name)
            todo += [
                r for r in nodes[name].get("inputs", {}).values() if isinstance(r, str)
            ]
    return keep


def _refollow(nodes: dict, old: list, new: list):
    """Rewrite `follows` paths that start with `old` to start with `new`."""
    for node in nodes.values():
        for name, ref in node.get("inputs", {}).items():
            if isinstance(ref, list) and ref[: len(old)] == old:
                node["inputs"][name] = [*new, *ref[len(old) :]]


def kernel_lock() -> dict:
    """The flake.lock `nix flake lock` writes for the template's flake.nix: the
    kernel-builder the repository's own flake.lock pins (its `kernels` input), and what
    it brings."""
    lock = _repo_lock()
    nodes = lock["nodes"]
    nodes["root"] = {"inputs": {"kernel-builder": "kernels"}}
    _refollow(nodes, ["kernels"], ["kernel-builder"])
    lock["nodes"] = {k: v for k, v in nodes.items() if k in _reachable(nodes, "root")}
    return lock


KERNEL_BUILDER_REV = kernel_lock()["nodes"]["kernels"]["locked"]["rev"]


def upstream_lock() -> dict:
    """kernel-builder's own flake.lock at KERNEL_BUILDER_REV: what its node locks in
    the repository's flake.lock, with it as the root."""
    lock = _repo_lock()
    nodes = lock["nodes"]
    keep = _reachable(nodes, "kernels")
    nodes["root"] = {"inputs": nodes["kernels"]["inputs"]}
    _refollow(nodes, ["kernels"], [])
    lock["nodes"] = {k: v for k, v in nodes.items() if k in keep | {"root"}}
    return lock


class FakeGitHub:
    """kernel-builder's repository as check_wrapping.py sees it: commits in `genuine`
    are upstream's, each with its own flake.lock; any other commit is a fork's."""

    def __init__(self):
        self.genuine = {KERNEL_BUILDER_REV: upstream_lock()}
        self.refs = {"git/ref/heads/torch-2.15.0-final"}
        self.calls = []
        self.down = False

    def __call__(self, path: str, raw: bool = False) -> str:
        self.calls.append(path)
        if self.down:
            raise urllib.error.URLError("network is unreachable")
        if path.startswith("compare/"):
            rev, base = path.removeprefix("compare/").split("...", 1)
            # as GitHub answers: a commit compared with itself is "identical"
            genuine = rev in self.genuine or rev == base
            return json.dumps({"behind_by": 0 if genuine else 3})
        if path.startswith("git/ref/"):  # upstream's branches and tags
            if path in self.refs:
                return "{}"
            raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
        rev = path.removeprefix("contents/flake.lock?ref=")
        if rev in self.genuine:
            return json.dumps(copy.deepcopy(self.genuine[rev]))
        raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
