"""Offline fast unit tests for ``orrery-zero/factory/v5/build_knowledge_packs.py`` (Gates G1..G7)."""
from __future__ import annotations

import ast
from collections import Counter
import gzip
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

FACTORY_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FACTORY_DIR.parent.parent
for _entry in (str(FACTORY_DIR), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from orrery import artifact_paths, data_pipeline, formats  # noqa: E402
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir  # noqa: E402
from v5 import attribution as at  # noqa: E402
from v5 import build_knowledge_packs as bkp  # noqa: E402
from v5 import licence_v5, stream_source  # noqa: E402

pytestmark = pytest.mark.fast

SHA_A = "a" * 40
EVAL_NEEDLE = (
    "unique_heldout_eval_canary alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron"
)


@pytest.fixture(scope="module")
def v5_tok_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a tiny 512-vocab BPE tokenizer with all 40 fixed Orrery v1 special tokens once per module."""
    tok_dir = tmp_path_factory.mktemp("v5_kp_tok")
    tok = Tokenizer(models.BPE(unk_token=formats.UNK))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        min_frequency=2,
        special_tokens=list(formats.SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = [
        f"Article {i}: encyclopedic prose on mathematics, systems engineering, physics, and history {i * 3}.\n\n"
        for i in range(180)
    ]
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    tok.save(str(tok_dir / "tokenizer.json"))
    return tok_dir


def _stage_workspace(tmp_path: Path, v5_tok_template: Path) -> tuple[Path, Path, Path]:
    """Create a confined ``(allowed_root, tok_dir, eval_dir)`` workspace inside ``tmp_path``."""
    root = tmp_path / "work"
    tok_dir = root / "tok"
    eval_dir = root / "evalsets"
    tok_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(v5_tok_template / "tokenizer.json", tok_dir / "tokenizer.json")
    (eval_dir / "canary_suite.jsonl").write_text(
        json.dumps({"task_id": "canary/0", "prompt": EVAL_NEEDLE}) + "\n",
        encoding="utf-8",
    )
    return root, tok_dir, eval_dir


@pytest.fixture()
def cloud_module() -> Any:
    path = REPO_ROOT / "orrery-zero" / "hf_cloud" / "orrery_cloud_train.py"
    spec = importlib.util.spec_from_file_location("cloud_privacy_v5_kp", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.fast
def test_g1_g7_import_hygiene_and_publication_home_path_clean(cloud_module: Any) -> None:
    """G1 + G7: importing build_knowledge_packs does not mutate CUDA_VISIBLE_DEVICES, and all new files pass cloud staging."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, sys; "
                "os.environ.pop('CUDA_VISIBLE_DEVICES', None); "
                f"sys.path.insert(0, {str(FACTORY_DIR)!r}); "
                "import v5.build_knowledge_packs; "
                "assert 'CUDA_VISIBLE_DEVICES' not in os.environ, os.environ.get('CUDA_VISIBLE_DEVICES')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    src_path = Path(bkp.__file__).resolve()
    reg_path = FACTORY_DIR / "v5" / "sources" / "wikimedia_wikipedia_en.json"
    this_test = Path(__file__).resolve()
    gitattributes = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.json text eol=lf" in gitattributes.splitlines(), ".gitattributes must pin *.json text eol=lf for Windows checkouts"
    for target in (src_path, reg_path, this_test):
        raw = target.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {target.name}"
        cloud_module._check_staging_file(target, root=REPO_ROOT)

    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=src_path.name)
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree)), "Bare assert forbidden under -OO (G5)"
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        if (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "dumps"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "json"
        ):
            kw = {k.arg: k.value for k in call.keywords}
            assert "allow_nan" in kw and isinstance(kw["allow_nan"], ast.Constant) and kw["allow_nan"].value is False


@pytest.mark.fast
def test_g6_wikimedia_wikipedia_en_registry_and_attribution_hosts() -> None:
    """G6: wikimedia_wikipedia_en.json loads in v5 registry and restricts licence URLs to _LICENCE_HOSTS."""
    reg = stream_source.load_registry()
    assert "wikimedia_wikipedia_en" in reg
    spec = reg["wikimedia_wikipedia_en"]
    assert spec.dataset_id == "wikimedia/wikipedia"
    assert spec.revision == bkp.WIKIPEDIA_EN_REVISION
    assert len(spec.revision) == 40
    assert spec.family == "wiki"
    assert spec.licence == "cc-by-sa-4.0"
    assert spec.licence_url == "https://creativecommons.org/licenses/by-sa/4.0/"

    raw = json.loads((FACTORY_DIR / "v5" / "sources" / "wikimedia_wikipedia_en.json").read_text(encoding="utf-8"))
    for url in (raw["licence_url"], *raw["attribution_licence_urls"].values()):
        assert at.url_problem(url) is None
        assert at.url_key(url)[0] in at._LICENCE_HOSTS


@pytest.mark.fast
def test_wikipedia_streaming_parquet_split_decon_hygiene_and_portable_manifest(
    tmp_path: Path,
    v5_tok_template: Path,
    cloud_module: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G1+G2+G4: Wikipedia Parquet streaming uses iter_batches (never read_row_group), splits long articles,
    drops eval-contaminated & secret rows, redacts home paths, and stamps relative tokenizer_dir + sha256."""
    root, tok_dir, eval_dir = _stage_workspace(tmp_path, v5_tok_template)
    out_dir = root / "packs" / "wikipedia_en_full_clean"

    synthetic_home = "/".join(("", "home", "alice_researcher", "notes.md"))
    synthetic_secret = "ghp_" + ("A" * 40)
    long_article = "\n\n".join(
        f"Section {idx}: detailed encyclopedic exposition on orbital mechanics, Fourier series, and thermodynamics "
        + ("alpha beta gamma delta " * 25)
        for idx in range(18)
    )
    rows = [
        {
            "id": "1",
            "url": "https://en.wikipedia.org/wiki/Orbital_mechanics",
            "title": "Orbital mechanics",
            "text": long_article,
        },
        {
            "id": "2",
            "url": "https://en.wikipedia.org/wiki/Linear_algebra",
            "title": "Linear algebra",
            "text": (
                "Linear algebra studies vector spaces and linear mappings between those spaces. "
                f"Reference file stored at {synthetic_home} during archival review. " * 3
            ),
        },
        {
            "id": "3",
            "url": "https://en.wikipedia.org/wiki/Contaminated_entry",
            "title": "Contaminated entry",
            "text": f"Historical summary containing {EVAL_NEEDLE} verbatim inside the body text for testing.",
        },
        {
            "id": "4",
            "url": "https://en.wikipedia.org/wiki/Leaked_credential",
            "title": "Leaked credential",
            "text": f"Configuration snippet carrying credential {synthetic_secret} that must be dropped before sharding.",
        },
        {
            "id": "5",
            "url": "https://en.wikipedia.org/wiki/Stub",
            "title": "Stub",
            "text": "Too short.",
        },
    ]

    def fake_lister(repo_id: str, revision: str) -> list[str]:
        assert repo_id == "wikimedia/wikipedia"
        assert revision == bkp.WIKIPEDIA_EN_REVISION
        return ["20231101.en/train-00000-of-00001.parquet"]

    def fake_fetcher(repo_id: str, revision: str, rel_filename: str, stage_dir: Path) -> Path:
        dst = stage_dir / Path(rel_filename).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), dst, row_group_size=2)
        return dst

    # Forbid pq.ParquetFile.read_row_group & pq.ParquetFile.read (G4).
    real_pq_file = pq.ParquetFile
    iter_calls: list[dict[str, Any]] = []

    class GuardedParquetFile:
        def __init__(self, path: Any) -> None:
            self._inner = real_pq_file(path)
            self.schema_arrow = self._inner.schema_arrow
            self.num_row_groups = self._inner.num_row_groups

        def __enter__(self) -> "GuardedParquetFile":
            return self

        def __exit__(self, *args: Any) -> None:
            self._inner.close()

        def read_row_group(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("read_row_group is forbidden; use iter_batches")

        def read(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("whole-file read is forbidden; use iter_batches")

        def iter_batches(self, **kwargs: Any) -> Any:
            iter_calls.append(dict(kwargs))
            return self._inner.iter_batches(**kwargs)

    monkeypatch.setattr(pq, "ParquetFile", GuardedParquetFile)

    preset = bkp.KNOWLEDGE_PACK_PRESETS["wikipedia_en_full"]
    small_preset = bkp.KnowledgePackPreset(
        **{**preset.__dict__, "max_part_chars": 2_400, "num_shards": 4, "val_target_tokens": 500}
    )
    proof = bkp.build_pack_from_preset(
        small_preset,
        out_dir=out_dir,
        tokenizer_dir=tok_dir,
        eval_dir=eval_dir,
        allowed_root=root,
        min_free_bytes=1,
        lister=fake_lister,
        fetcher=fake_fetcher,
    )

    assert iter_calls and all(c["batch_size"] <= 256 and len(c["row_groups"]) == 1 for c in iter_calls)
    assert proof["verify_manifest"] == "PASS"
    assert proof["blocked_hits"] == 0
    assert proof["contam_dropped"] == 1
    assert proof["stats"]["secret_dropped"] == 1
    assert proof["stats"]["short_dropped"] == 1
    assert proof["stats"]["long_articles_split"] == 1
    assert proof["stats"]["home_paths_redacted"] >= 1
    assert proof["licence_class"] == "share_alike_text"
    assert proof["eval_dir"] == "<WORK>/evalsets"

    man_path = out_dir / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert man["tokenizer_dir"] == "../../tok"
    assert not Path(man["tokenizer_dir"]).is_absolute()
    assert (out_dir / man["tokenizer_dir"]).resolve() == tok_dir.resolve()
    assert man["tokenizer_json_sha256"] == data_pipeline.compute_tokenizer_sha256(tok_dir)
    data_pipeline.verify_manifest(man_path, tokenizer_dir=tok_dir)

    # Confirm redacted username never entered tokenized uint16 shards and staging dir was cleaned up.
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    for info in [man["shards"]["val"], *man["shards"]["train_shards"]]:
        arr = np.fromfile(out_dir / info["filename"], dtype="<u2")
        assert int(arr[0]) == bkp.FILE_SEP_ID and int(arr[-1]) == bkp.EOS_ID
        decoded = tok.decode([int(t) for t in arr.tolist() if int(t) >= formats.NUM_SPECIAL_TOKENS])
        assert "alice_researcher" not in decoded
        assert "ghp_" not in decoded
        assert "unique_heldout_eval_canary" not in decoded

    for emitted in ("manifest.json", "DECONTAMINATION-PROOF.json", "ATTRIBUTION-NOTICE.md", "PROGRESS.json"):
        p = out_dir / emitted
        assert b"\r" not in p.read_bytes()
        cloud_module._check_staging_file(p, root=out_dir)
        txt = p.read_text(encoding="utf-8")
        if emitted.endswith(".json"):
            obj = json.loads(txt)
            assert artifact_paths.portable_value(obj, root) == obj
        else:
            for line in txt.splitlines():
                assert artifact_paths.portable_value(line, root) == line


@pytest.mark.fast
def test_g4_parquet_binary_length_bounds_before_python_materialization(tmp_path: Path) -> None:
    """G4: oversized Parquet cells are dropped via Arrow pc.binary_length before .as_py() runs."""
    root = tmp_path / "work"
    root.mkdir()
    _, root_pfx, _, _ = bkp.resolve_root_dir(root)
    pq_file = root / "sample.parquet"
    pq.write_table(pa.Table.from_pylist([{"title": "ok", "text": "x" * 200}]), pq_file)

    class ExplodingScalar:
        def as_py(self) -> Any:
            raise AssertionError("Oversized Arrow scalar materialized in Python")

    class ExplodingColumn:
        def __getitem__(self, index: int) -> ExplodingScalar:
            return ExplodingScalar()

    class FakeBatch:
        num_rows = 1

        def column(self, name: str) -> ExplodingColumn:
            return ExplodingColumn()

    class FakePF:
        schema_arrow = SimpleNamespace(names=["title", "text"])
        num_row_groups = 1

        def __enter__(self) -> "FakePF":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def iter_batches(self, **kwargs: Any) -> list[FakeBatch]:
            return [FakeBatch()]

    stats: Counter[str] = Counter()
    with (
        patch.object(pq, "ParquetFile", return_value=FakePF()),
        patch.object(pc, "cast", side_effect=lambda col, _dt: col),
        patch.object(pc, "binary_length", return_value=pa.array([1024])),
    ):
        got = list(
            bkp.iter_wikipedia_parquet_batches(
                str(pq_file),
                root_pfx=root_pfx,
                max_doc_bytes=512,
                stats=stats,
            )
        )
    assert got == []
    assert stats["oversize_dropped"] == 1


@pytest.mark.fast
def test_g6_wikimedia_sister_zero_wikipedia_overlap_and_permissive_non_sa_filter(
    tmp_path: Path,
    v5_tok_template: Path,
) -> None:
    """G6: wikimedia_sister drops 100% of Wikipedia + non-English rows; --permissive-non-sa-only drops CC-BY-SA."""
    root, tok_dir, eval_dir = _stage_workspace(tmp_path, v5_tok_template)

    sister_rows = [
        {
            "id": "wb1",
            "source": "wikimedia",
            "text": "Wikibooks chapter on discrete mathematics, combinatorics, graph theory, and recurrence relations. " * 3,
            "metadata": {
                "title": "Discrete Mathematics",
                "wiki": "enwikibooks",
                "url": "https://en.wikibooks.org/wiki/Discrete_Mathematics",
                "license": "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/",
            },
        },
        {
            "id": "wv1",
            "source": "wikimedia",
            "text": "Wikiversity lecture on operating systems, virtual memory paging, and kernel scheduling invariants. " * 3,
            "metadata": {
                "title": "Operating Systems",
                "wiki": "enwikiversity",
                "url": "https://en.wikiversity.org/wiki/Operating_Systems",
                "license": "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/",
            },
        },
        {
            "id": "wp_drop",
            "source": "wikipedia",
            "text": "English Wikipedia article that must be excluded completely from wikimedia_sister_clean. " * 4,
            "metadata": {
                "title": "Excluded Wikipedia Page",
                "wiki": "enwiki",
                "url": "https://en.wikipedia.org/wiki/Excluded",
                "license": "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/",
            },
        },
        {
            "id": "fr_drop",
            "source": "wikimedia",
            "text": "Chapitre francophone qui doit etre filtre hors du corpus anglophone wikimedia sister. " * 4,
            "metadata": {
                "title": "Chapitre",
                "wiki": "frwikibooks",
                "url": "https://fr.wikibooks.org/wiki/Chapitre",
                "license": "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/",
            },
        },
    ]

    def stage_gz(rows_to_write: list[dict[str, Any]]) -> Any:
        def _fetcher(_repo_id: str, _rev: str, rel_filename: str, stage_dir: Path) -> Path:
            dst = stage_dir / Path(rel_filename).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(dst, "wt", encoding="utf-8", newline="\n") as gf:
                for r in rows_to_write:
                    gf.write(json.dumps(r) + "\n")
            return dst

        return _fetcher

    sis_out = root / "wikimedia_sister_clean"
    sis_proof = bkp.build_common_pile_knowledge_pack(
        "wikimedia_sister",
        out_dir=sis_out,
        tokenizer_dir=tok_dir,
        eval_dir=eval_dir,
        allowed_root=root,
        num_shards=2,
        min_free_bytes=1,
        lister=lambda _r, _v: ["wikimedia-0000.json.gz"],
        fetcher=stage_gz(sister_rows),
    )
    assert sis_proof["stats"]["filtered_out"] == 2
    assert sis_proof["train_docs"] + sis_proof["val_docs"] == 2
    assert sis_proof["licence_class"] == "share_alike_text"
    assert set(sis_proof["per_source_train_docs"]).issubset({"wikibooks", "wikiversity"})

    # Now test --permissive-non-sa-only on peps_arxiv_science: CC-BY-SA-4.0 arXiv paper is dropped,
    # keeping Public Domain PEP + CC-BY-4.0 arXiv paper -> licence_class == "attribution" in CLASS_ORDER.
    arxiv_rows = [
        {
            "id": "a1",
            "text": "Open-access arXiv paper on numerical linear algebra and Krylov subspace preconditioning methods. " * 3,
            "metadata": {
                "title": "Krylov Preconditioning",
                "license": "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/",
            },
        },
        {
            "id": "a2",
            "text": "Open-access arXiv paper on convex optimization and proximal gradient convergence guarantees. " * 3,
            "metadata": {
                "title": "Proximal Convergence",
                "license": "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/",
            },
        },
        {
            "id": "a_sa",
            "text": "ShareAlike arXiv paper that must be excluded when --permissive-non-sa-only is requested. " * 3,
            "metadata": {
                "title": "ShareAlike Paper",
                "license": "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/",
            },
        },
    ]
    pep_rows = [
        {
            "id": "pep8",
            "text": "Python Enhancement Proposal describing code layout, indentation, imports, and naming conventions. " * 3,
            "metadata": {"title": "PEP 8", "license": "Public Domain"},
        }
    ]

    def multi_fetcher(repo_id: str, _rev: str, rel_filename: str, stage_dir: Path) -> Path:
        chosen = pep_rows if "python_enhancement" in repo_id else arxiv_rows
        return stage_gz(chosen)(repo_id, _rev, rel_filename, stage_dir)

    non_sa_out = root / "peps_arxiv_non_sa"
    non_sa_proof = bkp.build_common_pile_knowledge_pack(
        "peps_arxiv_science",
        out_dir=non_sa_out,
        tokenizer_dir=tok_dir,
        eval_dir=eval_dir,
        allowed_root=root,
        permissive_non_sa_only=True,
        num_shards=2,
        min_free_bytes=1,
        lister=lambda _r, _v: ["shard-0000.json.gz"],
        fetcher=multi_fetcher,
    )
    assert non_sa_proof["stats"]["licence_filtered_out"] == 1
    assert non_sa_proof["licence_class"] == "attribution"
    assert non_sa_proof["licence_class"] in licence_v5.CLASS_ORDER
    man_non_sa = json.loads((non_sa_out / "manifest.json").read_text(encoding="utf-8"))
    assert man_non_sa["licence_class"] == "attribution"
    assert man_non_sa["permissive_non_sa_only"] is True


@pytest.mark.fast
def test_g2_g3_confinement_traversal_reserved_names_symlink_and_hardlink_refusal(
    tmp_path: Path,
    v5_tok_template: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G2+G3+G4: reject unpinned revisions, path escape, Windows reserved filenames, symlinks/reparse, and hardlinks."""
    root, tok_dir, eval_dir = _stage_workspace(tmp_path, v5_tok_template)

    for bad_rev in ("main", "A" * 40, "a" * 39, "g" * 40, ""):
        with pytest.raises(ValueError, match="40-character lowercase hex"):
            bkp.validate_hex40_revision(bad_rev)

    for bad_fname in (
        "../escape.parquet",
        "sub/../../escape.parquet",
        ".. /sample.parquet",
        "data./sample.parquet",
        "aux.parquet",
        "CON.json.gz",
        "p/CONIN$.parquet",
        "lpt9.jsonl",
        "c:drive.parquet",
        "a\\b.parquet",
    ):
        with pytest.raises(ValueError, match="filename"):
            bkp.validate_hub_filename(bad_fname)

    # Escape outside --allowed-root refused before touching filesystem outside root.
    outside_out = tmp_path / "outside_pack"
    with pytest.raises(ValueError, match="escapes allowed_root"):
        bkp.build_wikipedia_pack(
            out_dir=outside_out,
            tokenizer_dir=tok_dir,
            eval_dir=eval_dir,
            allowed_root=root,
        )
    assert not outside_out.exists()

    # Sibling prefix attack (work_evil vs work) refused.
    sibling_evil = tmp_path / "work_evil" / "out"
    with pytest.raises(ValueError, match="escapes allowed_root"):
        bkp.build_wikipedia_pack(
            out_dir=sibling_evil,
            tokenizer_dir=tok_dir,
            eval_dir=eval_dir,
            allowed_root=root,
        )

    # Cross-volume relative_tokenizer_dir failure refuses BEFORE creating out_dir (G2).
    uncreated_out = root / "never_created"
    real_relpath = data_pipeline.os.path.relpath

    def cross_vol_relpath(path_arg: Any, start_arg: Any = os.curdir) -> str:
        if os.path.normcase(os.path.abspath(str(start_arg))) == os.path.normcase(os.path.abspath(str(uncreated_out))):
            raise ValueError("different volume")
        return real_relpath(path_arg, start_arg)

    with monkeypatch.context() as mp:
        mp.setattr(data_pipeline.os.path, "relpath", cross_vol_relpath)
        with pytest.raises(ValueError, match="same volume"):
            bkp.build_wikipedia_pack(
                out_dir=uncreated_out,
                tokenizer_dir=tok_dir,
                eval_dir=eval_dir,
                allowed_root=root,
            )
    assert not uncreated_out.exists()

    # Reparse point on target path is refused cleanly.
    reparse_target = root / "reparse_out"
    reparse_target.mkdir()
    real_os_lstat = os.lstat

    def fake_lstat(p: Any) -> Any:
        st = real_os_lstat(p)
        if os.path.normcase(os.path.abspath(str(p))) == os.path.normcase(str(reparse_target)):
            return SimpleNamespace(
                st_mode=stat.S_IFLNK | 0o777,
                st_file_attributes=0x400,
                st_nlink=1,
            )
        return st

    with monkeypatch.context() as mp:
        mp.setattr(os, "lstat", fake_lstat)
        with pytest.raises(ValueError, match="symlink|reparse|link"):
            bkp.build_wikipedia_pack(
                out_dir=reparse_target,
                tokenizer_dir=tok_dir,
                eval_dir=eval_dir,
                allowed_root=root,
            )

    # Hardlink refusal on confined write target.
    orig_file = root / "orig.json"
    orig_file.write_text("{}\n", encoding="utf-8")
    hard_alias = root / "hard_alias.json"
    try:
        os.link(orig_file, hard_alias)
    except OSError as exc:
        pytest.skip(f"hardlinks unavailable: {type(exc).__name__}")
    _, root_pfx, root_nc, root_pfx_nc = bkp.resolve_root_dir(root)
    with pytest.raises(ValueError, match="hardlink"):
        bkp._confine_path(
            hard_alias,
            str(root.resolve()),
            root_pfx,
            root_nc,
            root_pfx_nc,
            label="hard_alias",
            for_write=True,
        )


@pytest.mark.fast
def test_g5_missing_inputs_nan_rejection_and_python_oo_guard_survival(
    tmp_path: Path,
    v5_tok_template: Path,
) -> None:
    """G5: missing tokenizer/eval raise FileNotFoundError, allow_nan=False rejects NaN, and -OO preserves special-id guard."""
    root, tok_dir, eval_dir = _stage_workspace(tmp_path, v5_tok_template)

    with pytest.raises(FileNotFoundError):
        bkp.build_wikipedia_pack(
            out_dir=root / "out1",
            tokenizer_dir=root / "missing_tok",
            eval_dir=eval_dir,
            allowed_root=root,
        )

    with pytest.raises(FileNotFoundError):
        bkp.build_wikipedia_pack(
            out_dir=root / "out2",
            tokenizer_dir=tok_dir,
            eval_dir=root / "missing_eval",
            allowed_root=root,
        )

    with pytest.raises(ValueError):
        bkp._json_dumps({"bad": float("nan")})

    # Copy tiny_tokenizer_dir() (only 4 special tokens, missing <|file_sep|>=15) into root/bad_tok
    # and run build_knowledge_packs.py under `python -OO` (optimize=2) to prove the guard is NOT stripped!
    bad_tok = root / "bad_tok"
    bad_tok.mkdir()
    shutil.copy2(tiny_tokenizer_dir() / "tokenizer.json", bad_tok / "tokenizer.json")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [
            sys.executable,
            "-OO",
            str(Path(bkp.__file__).resolve()),
            "--pack",
            "wikipedia_en_full",
            "--out-dir",
            str(root / "oo_out"),
            "--tokenizer-dir",
            str(bad_tok),
            "--eval-dir",
            str(eval_dir),
            "--allowed-root",
            str(root),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Tokenizer special token ID mismatch" in proc.stderr
    assert not (root / "oo_out").exists()


@pytest.mark.fast
def test_r1_redos_url_sanitization_binary_length_and_predownload_licence_short_circuit(
    tmp_path: Path,
    v5_tok_template: Path,
) -> None:
    """R1 regressions: O(N) copyleft header scan (<50ms on 48 KB), strict urlsplit Wikimedia sister host checks,
    fail-closed Parquet binary_length, non-string row licence rejection, and 0-download fixed_licence short-circuit."""
    # 1. 48 KB ReDoS payload completes in < 50 ms with zero backtracking.
    adversarial_header = "spdx-license-identifier:" + (" " * 48_000)
    t0 = time.perf_counter()
    hit = bkp.has_copyleft_header(adversarial_header)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert hit is False
    assert elapsed_ms < 50.0, f"has_copyleft_header took {elapsed_ms:.2f} ms (>= 50 ms)"
    assert bkp.has_copyleft_header("SPDX-License-Identifier: GPL-3.0-only") is True
    assert bkp.has_copyleft_header("/* GNU Affero General Public License v3 */") is True
    assert bkp.has_copyleft_header("SPDX-License-Identifier: MIT") is False

    # 2. Strict urlsplit hostname validation in accept_wikimedia_sister_row.
    assert bkp.accept_wikimedia_sister_row(
        {"source": "wikimedia", "metadata": {"url": "https://en.evil.com@fr.wikibooks.org/wiki/Page"}}
    ) == (False, "")
    assert bkp.accept_wikimedia_sister_row(
        {"source": "wikimedia", "metadata": {"url": "https://example.com/wikibooks/foo"}}
    ) == (False, "")
    assert bkp.accept_wikimedia_sister_row(
        {"source": "wikimedia", "metadata": {"url": "https://evilwikibooks.org/wiki/Calculus"}}
    ) == (False, "")
    assert bkp.accept_wikimedia_sister_row(
        {"source": "wikimedia", "metadata": {"url": "https://en.wikipedia.org/wiki/Calculus"}}
    ) == (False, "")
    assert bkp.accept_wikimedia_sister_row(
        {"source": "wikimedia", "metadata": {"url": "https://en.wikibooks.org/wiki/Calculus"}}
    ) == (True, "wikibooks")

    # 3. Fail-closed Parquet binary_length when column cannot be cast to large_binary.
    root, tok_dir, eval_dir = _stage_workspace(tmp_path, v5_tok_template)
    _, root_pfx, _, _ = bkp.resolve_root_dir(root)
    bad_pq = root / "bad_int_text.parquet"
    pq.write_table(pa.Table.from_pydict({"title": ["t1"], "text": [[1, 2, 3]]}), bad_pq)
    with pytest.raises(ValueError, match="length-checked"):
        list(bkp.iter_wikipedia_parquet_batches(str(bad_pq), root_pfx=root_pfx))

    # 4. --permissive-non-sa-only on wikipedia_en_full short-circuits BEFORE lister/fetcher (0 shard downloads),
    # and non-string row licence fails closed even if fixed_licence were permissive.
    lister_calls: list[str] = []
    fetcher_calls: list[str] = []

    def spy_lister(repo_id: str, _rev: str) -> list[str]:
        lister_calls.append(repo_id)
        return ["20231101.en/train-00000-of-00001.parquet"]

    def spy_fetcher(repo_id: str, _rev: str, rel_filename: str, _stage_dir: Path) -> Path:
        fetcher_calls.append(f"{repo_id}:{rel_filename}")
        raise AssertionError("fetcher must not be invoked when fixed_licence is rejected by --permissive-non-sa-only")

    with pytest.raises(ValueError, match="requires at least 2 admitted documents"):
        bkp.build_wikipedia_pack(
            out_dir=root / "wiki_non_sa_out",
            tokenizer_dir=tok_dir,
            eval_dir=eval_dir,
            allowed_root=root,
            permissive_non_sa_only=True,
            min_free_bytes=1,
            lister=spy_lister,
            fetcher=spy_fetcher,
        )
    assert lister_calls == []
    assert fetcher_calls == []

    # Non-string per-row licence value fails closed instead of falling back to fixed_licence.
    mixed_src = bkp.KnowledgeSourceConfig(
        repo_id="common-pile/python_enhancement_proposals_filtered",
        revision=bkp.CP_PEPS_REVISION,
        file_globs=("*.jsonl",),
        prefix="peps",
        fixed_licence="CC0-1.0",
        licence_field="metadata.license",
    )
    mixed_preset = bkp.KnowledgePackPreset(
        key="mixed_test",
        out_subdir="mixed_test_clean",
        num_shards=2,
        val_target_tokens=200,
        default_licence_class="public_domain",
        licence_id="CC0-1.0",
        non_sa_licence_id="CC0-1.0",
        license_summary="Test preset",
        sources=(mixed_src,),
        min_chars=40,
    )
    mixed_rows = [
        {
            "id": "ok1",
            "text": "Valid public domain document one on compiler design and register allocation algorithms. " * 2,
            "metadata": {"title": "Doc 1", "license": "CC0-1.0"},
        },
        {
            "id": "ok2",
            "text": "Valid public domain document two on deterministic finite automata and lexical analysis. " * 2,
            "metadata": {"title": "Doc 2", "license": "CC0-1.0"},
        },
        {
            "id": "bad_non_str",
            "text": "Document carrying non-string license list that must fail closed rather than inherit fixed_licence. " * 2,
            "metadata": {"title": "Bad Lic", "license": ["GPL-3.0-only"]},
        },
    ]

    def write_mixed_jsonl(_repo_id: str, _rev: str, rel_filename: str, stage_dir: Path) -> Path:
        dst = stage_dir / Path(rel_filename).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(json.dumps(r) for r in mixed_rows) + "\n", encoding="utf-8")
        return dst

    mixed_proof = bkp.build_pack_from_preset(
        mixed_preset,
        out_dir=root / "mixed_out",
        tokenizer_dir=tok_dir,
        eval_dir=eval_dir,
        allowed_root=root,
        min_free_bytes=1,
        lister=lambda _r, _v: ["part-0000.jsonl"],
        fetcher=write_mixed_jsonl,
    )
    assert mixed_proof["stats"]["licence_filtered_out"] == 1
    assert mixed_proof["train_docs"] + mixed_proof["val_docs"] == 2
