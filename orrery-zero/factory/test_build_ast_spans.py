"""Offline tests for build_ast_spans (plan C2-4): fixture ByteLevel tokenizer, tiny shards, CPU only."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_ast_spans as B  # noqa: E402

SEP, EOS = 15, 2
N_SPECIAL = 40
MERGES = ["def", " x", " f", "(x", "):", "\n    ", "return", " return", "()", ":\n", "class", " A", "pass", "\nx", " =", " 1",
          " g", "(1)", "(x)", " +", " print", ' "x"', "\n\n"]


def _tokenizer_json(pre: str = "ByteLevel") -> dict:
    b2u = B.bytes_to_unicode()
    vocab = {}
    for i in range(256):
        vocab[b2u[i]] = N_SPECIAL + i
    for k, m in enumerate(MERGES):
        vocab["".join(b2u[b] for b in m.encode())] = N_SPECIAL + 256 + k
    added = [{"id": i, "content": f"<|sp{i}|>", "special": True} for i in range(N_SPECIAL)]
    return {
        "added_tokens": added,
        "pre_tokenizer": {"type": pre},
        "decoder": {"type": pre},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }


class Enc:
    """Greedy longest-match encoder over the fixture vocab (a stand-in for the real BPE)."""

    def __init__(self) -> None:
        tj = _tokenizer_json()
        self.tk = B.ByteTokenizer(tj)
        self.by_bytes = {b: i for i, b in enumerate(self.tk.table) if b is not None and i >= N_SPECIAL}
        self.longest = max(len(b) for b in self.by_bytes)

    def encode(self, data: bytes) -> list[int]:
        out, i = [], 0
        while i < len(data):
            for ln in range(min(self.longest, len(data) - i), 0, -1):
                tid = self.by_bytes.get(data[i : i + ln])
                if tid is not None:
                    out.append(tid)
                    i += ln
                    break
        return out

    def doc(self, path: str, code: str) -> np.ndarray:
        return np.array([SEP, *self.encode(path.encode() + b"\n" + code.encode()), EOS], dtype=np.uint16)


PY_OK = "def f(x):\n    return x + g(x)\n\nclass A:\n    pass\n"


@pytest.fixture(scope="module")
def enc() -> Enc:
    return Enc()


def _pairs(marks: np.ndarray) -> list[tuple[int, int, int]]:
    stack, out = [], []
    for pos, m in enumerate(marks.tolist()):
        if m & 7:
            stack.append((m & 7, pos))
        if (m >> 3) & 7:
            k, st = stack.pop()
            assert k == (m >> 3) & 7
            out.append((k, st, pos))
    assert not stack
    return out


def test_fixture_encoder_roundtrips_bytes(enc):
    d = enc.doc("a/mod.py", PY_OK)
    body = b"".join(enc.tk.bytes_of(int(t)) for t in d[1:-1])
    assert body == b"a/mod.py\n" + PY_OK.encode()


def test_marks_balance_align_and_cover_only_code(enc):
    d = enc.doc("a/mod.py", PY_OK)
    stats: dict = {}
    marks = B.mark_document(d, enc.tk, SEP, EOS, stats=stats)
    assert marks.shape == d.shape and marks.dtype == np.uint8
    assert int(((marks & 7) != 0).sum()) == int((((marks >> 3) & 7) != 0).sum()) > 0
    nl_tok = next(i for i, t in enumerate(d.tolist()) if b"\n" in (enc.tk.bytes_of(t) or b""))
    assert (marks[: nl_tok + 1] == 0).all(), "the header (and the file_sep token) carry no mark"
    assert marks[-1] == 0 and marks[0] == 0, "<eos> and <file_sep> carry no mark"
    assert stats["languages"]["python"]["parsed"] == 1 and stats["languages"]["python"]["spans"] > 0
    # every matched pair re-parses to a real node's source text
    nodes = {ast.get_source_segment(PY_OK, n) for n in ast.walk(ast.parse(PY_OK)) if hasattr(n, "end_lineno")}
    for kind, a, b in _pairs(marks):
        text = b"".join(enc.tk.bytes_of(int(t)) for t in d[a : b + 1]).decode().strip()
        assert text in nodes, text
    assert (marks[1:-1][np.flatnonzero(marks[1:-1] & 0x80)] & 0x80).all()
    assert int(((marks & 0x40) != 0).sum()) == 1


def test_unparsed_docs_are_unmarked_and_counted(enc):
    stats: dict = {}
    py2 = enc.doc("old.py", 'print "x"\n')
    c = enc.doc("a.c", "int main() { return 0; }\n")
    nopath = np.array([SEP, *enc.encode(b"nonewline"), EOS], dtype=np.uint16)
    for d in (py2, c, nopath):
        assert (B.mark_document(d, enc.tk, SEP, EOS, stats=stats) == 0).all()
    assert stats["unparsed_reasons"] == {"parse_failed": 1, "no_provider": 1, "no_header_newline": 1}
    # a special token inside the body cannot be mapped to bytes
    weird = np.array([SEP, *enc.encode(b"a.py\nx = 1\n"), 12, EOS], dtype=np.uint16)
    assert (B.mark_document(weird, enc.tk, SEP, EOS) == 0).all()


def test_token_straddling_the_header_newline_is_not_marked(enc):
    d = enc.doc("a.py", "x = f(1)\n")
    toks = d[1:-1].tolist()
    straddle = enc.by_bytes[b"\nx"]
    assert straddle in toks, "fixture must contain a token spanning the header newline"
    marks = B.mark_document(d, enc.tk, SEP, EOS)
    assert marks[1 + toks.index(straddle)] == 0
    assert not any(t for t in (marks[: 1 + toks.index(straddle) + 1] & 0x3F))


def test_non_bytelevel_tokenizer_is_refused():
    with pytest.raises(ValueError, match="ByteLevel"):
        B.ByteTokenizer(_tokenizer_json(pre="Whitespace"))


def _write_shard_dir(root: Path, enc: Enc) -> tuple[Path, np.ndarray]:
    tokd = root / "tok"
    tokd.mkdir()
    (tokd / "tokenizer.json").write_text(json.dumps(_tokenizer_json()), encoding="utf-8")
    docs = []
    for i in range(80):
        docs.append(enc.doc(f"p/m{i}.py", PY_OK if i % 5 else "print 'x'\n"))
    docs.append(enc.doc("p/x.c", "int x;\n"))
    tokens = np.concatenate(docs)
    sd = root / "shards"
    sd.mkdir()
    tokens.tofile(sd / "train_000.bin")
    tj_sha = hashlib.sha256((tokd / "tokenizer.json").read_bytes()).hexdigest()
    manifest = {
        "tokenizer_dir": "../tok",
        "tokenizer_json_sha256": tj_sha,
        "file_sep_token_id": SEP,
        "eos_token_id": EOS,
        "shards": {"train_shards": [{"filename": "train_000.bin", "num_tokens": int(tokens.shape[0]),
                                      "sha256": hashlib.sha256(tokens.tobytes()).hexdigest()}]},
    }
    (sd / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return sd, tokens


def test_build_writes_sidecars_report_and_feeds_the_ast_loader(tmp_path, enc):
    sd, tokens = _write_shard_dir(tmp_path, enc)
    before = hashlib.sha256((sd / "train_000.bin").read_bytes()).hexdigest()
    out = tmp_path / "ast_out"
    report = B.build(sd, out)
    side = np.fromfile(out / "train_000.astb", dtype=np.uint8)
    assert side.shape[0] == tokens.shape[0], "sidecar length equals the shard's token count"
    assert hashlib.sha256((sd / "train_000.bin").read_bytes()).hexdigest() == before, "the shard dir is only read"
    assert report["sidecars"][0]["sha256"] == hashlib.sha256(side.tobytes()).hexdigest()
    assert json.loads((out / "ast_spans.json").read_text())["schema"] == B.SCHEMA
    py = report["languages"]["python"]
    assert py["docs"] == 80 and py["parsed"] == 64 and report["unparsed_reasons"]["parse_failed"] == 16
    assert report["languages"]["(unknown)"] == {"docs": 1, "parsed": 0, "spans": 0, "tokens": 0}
    assert report["manifest_sha256"] and report["grammar_versions"]["python"]
    with pytest.raises(ValueError, match="not empty"):
        B.build(sd, out)
    # the loader consumes it: AST FIM mode over the built sidecar, doc boundary = <file_sep>
    import torch  # noqa: F401
    from orrery.data_pipeline import PinnedShardLoader, SidecarSpec

    with PinnedShardLoader(sd / "train_000.bin", seq_len=64, batch_size=2, pin_memory=False, allow_epochs=True,
                           bos_id=SEP, eos_id=EOS, fim_rate=1.0, fim_mode="ast", fim_ast_fraction=1.0,
                           sidecars={"ast": SidecarSpec([out / "train_000.astb"])}) as ld:
        for _ in range(20):
            x, _, s = ld.next_batch("cpu")
            assert x.shape == s["ast"].shape
        assert ld.fim_ast_stats["ast_attempts"] > 0
        assert ld.fim_ast_fallback_share < 1.0


def test_report_loads_as_manifest_sidecar_table_and_refuses_changes(tmp_path, enc):
    from orrery.data_pipeline import load_manifest, sidecar_specs_from_ast_report

    sd, _ = _write_shard_dir(tmp_path, enc)
    out = tmp_path / "ast_out"
    B.build(sd, out)
    manifest = load_manifest(sd / "manifest.json")
    specs = sidecar_specs_from_ast_report(out / "ast_spans.json", manifest)
    assert set(specs) == {"ast"} and specs["ast"].paths == ((out / "train_000.astb").resolve(),)
    import torch  # noqa: F401
    from orrery.data_pipeline import PinnedShardLoader

    with PinnedShardLoader(sd / "train_000.bin", seq_len=64, batch_size=2, pin_memory=False, allow_epochs=True,
                           bos_id=SEP, eos_id=EOS, fim_rate=1.0, fim_mode="ast", fim_ast_fraction=1.0, sidecars=specs) as ld:
        ld.next_batch("cpu")
    wrong = dict(manifest)
    wrong["shards"] = {"train_shards": [{**manifest["shards"]["train_shards"][0], "sha256": "0" * 64}]}
    with pytest.raises(ValueError, match="different shard"):
        sidecar_specs_from_ast_report(out / "ast_spans.json", wrong)
    data = bytearray((out / "train_000.astb").read_bytes())
    data[0] ^= 0x01
    (out / "train_000.astb").write_bytes(bytes(data))
    with pytest.raises(ValueError, match="manifest pins"):
        sidecar_specs_from_ast_report(out / "ast_spans.json", manifest)
