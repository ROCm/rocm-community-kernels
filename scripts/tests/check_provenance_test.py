import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_provenance  # noqa: E402

COMMIT = "62cb8decfb907e74a5cecebf0860d5efce47531e"
AITER = {"csrc/include/a.h": b"// a\n", "csrc/kernels/k.cu": b"// k\n"}


def make_kernel(root: Path, files=None, repo="https://github.com/ROCm/aiter") -> Path:
    k = root / "aiter-demo"
    listed = []
    for source, data in (files or AITER).items():
        path = "aiter/" + source.replace(".cu", ".hip")
        (k / path).parent.mkdir(parents=True, exist_ok=True)
        (k / path).write_bytes(data)
        listed.append(
            {"path": path, "source": source, "sha256": hashlib.sha256(data).hexdigest()}
        )
    prov = {"aiter": {"repo": repo, "commit": COMMIT}, "files": listed}
    (k / "PROVENANCE.json").write_text(json.dumps(prov))
    return k


def fetch(commit, path):
    assert commit == COMMIT
    return AITER[path]


def codes(findings):
    return [f.code for f in findings]


def test_exact_copies_pass(tmp_path):
    k = make_kernel(tmp_path)
    assert check_provenance.check(k) == []
    assert check_provenance.check(k, fetch) == []


def test_edited_extra_and_missing_files(tmp_path):
    k = make_kernel(tmp_path)
    (k / "aiter/csrc/include/a.h").write_bytes(b"// a, edited\n")
    (k / "aiter/csrc/include/extra.h").write_bytes(b"// not listed\n")
    (k / "aiter/csrc/kernels/k.hip").unlink()
    assert sorted(codes(check_provenance.check(k))) == [
        "vendored-changed",
        "vendored-missing",
        "vendored-unlisted",
    ]


def test_listed_hash_that_is_not_aiter(tmp_path):
    # The copy matches PROVENANCE.json, but PROVENANCE.json doesn't match ROCm/aiter.
    k = make_kernel(tmp_path, files={"csrc/include/a.h": b"// something else\n"})
    assert check_provenance.check(k) == []
    assert codes(check_provenance.check(k, fetch)) == ["vendored-not-aiter"]


def test_only_rocm_aiter(tmp_path):
    k = make_kernel(tmp_path, repo="https://github.com/someone/aiter")
    assert codes(check_provenance.check(k, fetch)) == ["provenance-repo"]
    (k / "PROVENANCE.json").unlink()
    assert codes(check_provenance.check(k)) == ["provenance"]
