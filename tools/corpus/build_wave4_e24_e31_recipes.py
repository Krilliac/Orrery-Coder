"""Offline Wave-4 corpus recipe compiler and reviewed-record preflight.

This file does not fetch corpora, train a model, or open model weights. Candidate
sources without immutable revisions remain visible in recipes but fail admission.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
import fnmatch
import getpass
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import socket
import stat
import sys
import unicodedata
from typing import Any
from urllib.parse import unquote, urlsplit
from uuid import uuid4


LANE = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = Path("configs/wave4_e24_e31")
NODE1_ROOT = "/data/orrery/moe-32x1"
BUCKET_ROOT = "/bucket/moe-32x1-v1"
TOKENIZER_SHA256 = "4fd99c5408976bba5de83b7ad31ea21c2fecdf97e0e82b9916ebf497899166ba"
EVAL_SUITES = (
    "apps arc_challenge arc_easy bfcl boolq codecontests cruxeval ds1000 hellaswag "
    "humaneval humaneval_plus intercode lambada livecodebench mbpp mbpp_plus "
    "mcp_universe multipl_e nl2bash nl2sh_alfa piqa shio tau2 winogrande"
).split()
EXTRA_EVAL_SUITES = {
    "e24": ["aime", "math500"],
    "e25": ["mini_f2f", "proofnet"],
    "e26": ["flores", "wmt"],
    "e27": ["flores", "wmt"],
    "e28": ["medqa", "pubmedqa"],
    "e29": ["mmlu_humanities"],
    "e30": ["ds1000", "mmlu_statistics"],
    "e31": ["swe_bench", "cruxeval"],
}
TITLES = {
    "e24": "Algorithms & Competitive Programming",
    "e25": "Formal Verification & Proof Assistants",
    "e26": "Multilingual European",
    "e27": "Multilingual CJK & Global",
    "e28": "Medicine & Life Sciences",
    "e29": "Humanities, History & Tutoring",
    "e30": "Statistics & Data Science",
    "e31": "Verification & Self-Correction",
}


def git_source(repo: str, revision: str, license_file: str, license_id: str,
               include: list[str], exclude: list[str]) -> dict:
    """An immutable code candidate; file notices and human origin still need review."""
    return {
        "dataset_id": f"github/{repo}",
        "revision": revision,
        "revision_kind": "git_sha1",
        "revision_required_before_ingestion": False,
        "source_url": f"https://github.com/{repo}/tree/{revision}",
        "rights_url": f"https://github.com/{repo}/blob/{revision}/{license_file}",
        "license_allowlist": [license_id],
        "license_field": "per-file SPDX/header or reviewed repository notice",
        "text_field": "source file body",
        "path_field": "repository-relative path",
        "group_by": "upstream repository and logical work",
        "include": include,
        "exclude": exclude + ["vendor/**", "third_party/**", "generated/**", "node_modules/**"],
        "rights_note": "Keep original notices; reject overrides, vendored content and AI-authored contributions.",
    }


def candidate_source(dataset: str, url: str, licenses: list[str], *,
                     text_field: str, license_field: str, group_by: str,
                     include: list[str], exclude: list[str], note: str) -> dict:
    """A license lead, not a snapshot or blanket permission to ingest."""
    return {
        "dataset_id": dataset,
        "revision": None,
        "revision_kind": "snapshot_sha256",
        "rights_evidence_sha256": None,
        "revision_required_before_ingestion": True,
        "source_url": url,
        "rights_url": url,
        "license_allowlist": licenses,
        "license_field": license_field,
        "text_field": text_field,
        "path_field": None,
        "group_by": group_by,
        "include": include,
        "exclude": exclude,
        "rights_note": note,
    }


SOURCES = {
    "algorithms_python": git_source(
        "TheAlgorithms/Python", "9059f70e80e3be3c987b9e7c20d63f5053b0d440", "LICENSE.md", "MIT",
        ["**/*.py", "**/*.md"], ["**/tests/**", "**/data/**"]),
    "algorithms_cpp": git_source(
        "TheAlgorithms/C-Plus-Plus", "d60c9974d30efb0cfad0175487227e03be8c403e", "LICENSE", "MIT",
        ["**/*.cpp", "**/*.hpp", "**/*.h", "**/*.md"], ["**/tests/**", "**/data/**"]),
    "ac_library": git_source(
        "atcoder/ac-library", "864245a00b00dd008d1abfdc239618fdb7d139da", "LICENSE", "CC0-1.0",
        ["atcoder/**", "document_en/**", "document_ja/**"],
        ["document_en/lib/**", "document_ja/lib/**"]),
    "mathlib4": git_source(
        "leanprover-community/mathlib4", "b7808c32e98265187e4a9da8ff7380cebbf94efc", "LICENSE",
        "Apache-2.0", ["Mathlib/**/*.lean"], ["Mathlib/**/test/**"]),
    "lean4": git_source(
        "leanprover/lean4", "6dbc49f1acc18c461dc4500871ba6b9cd4a9b89f", "LICENSE",
        "Apache-2.0", ["src/**/*.lean", "doc/**/*.md"], ["src/lake/tests/**"]),
    "tla_modules": git_source(
        "tlaplus/CommunityModules", "1208ecff78e617762ca5d85d2bcdd75a06cc7a13", "LICENSE", "MIT",
        ["**/*.tla", "**/*.md"], ["**/examples/third_party/**"]),
    "z3": git_source(
        "Z3Prover/z3", "0cf6503b3b6f5a6121393dad3916d9b93596eda1", "LICENSE.txt", "MIT",
        ["src/**/*.cpp", "src/**/*.h", "doc/**/*.md"], ["examples/**"]),
    "tatoeba": candidate_source(
        "tatoeba/text-sentence-export", "https://tatoeba.org/en/downloads",
        ["CC-BY-2.0-FR", "CC0-1.0"], text_field="sentence text",
        license_field="per-sentence license and author", group_by="sentence and translation graph",
        include=["text sentences with IDs and author/license metadata"],
        exclude=["audio", "unknown license", "third-party import without rights"],
        note="Pin one export and its hash; preserve sentence author attribution and group translations."),
    "common_voice": candidate_source(
        "mozilla/common-voice-language-sentences",
        "https://common-voice.github.io/common-voice-docs/en/datasets/data-rights/",
        ["CC0-1.0"], text_field="validated sentence text",
        license_field="specific language dataset rights", group_by="sentence and language",
        include=["CC0 language dataset sentence text only"],
        exclude=["audio", "speaker demographics", "domain-specific datasets with other licenses"],
        note="Pin release and language; verify that the selected dataset is CC0, not merely Common Voice branded."),
    "wikidata": candidate_source(
        "wikidata/structured-entity-export", "https://www.wikidata.org/wiki/Wikidata:Copyright",
        ["CC0-1.0"], text_field="original label or description",
        license_field="namespace rights", group_by="entity or lexeme ID",
        include=["main", "Property", "Lexeme", "EntitySchema"],
        exclude=["other namespaces", "generated prose", "external linked page text"],
        note="Use only original structured records in the CC0 namespaces; pin a dated dump and digest."),
    "pmc_oa": candidate_source(
        "pmc/open-access-subset", "https://pmc.ncbi.nlm.nih.gov/tools/openftlist/",
        ["CC-BY-4.0", "CC0-1.0"], text_field="article body prose",
        license_field="article-level license in OA metadata", group_by="PMCID and DOI",
        include=["licensed article body"],
        exclude=["patient narratives", "PHI", "third-party figures", "supplements without matching rights"],
        note="The OA subset has mixed terms; select only article-level allowed licenses and pin snapshot."),
    "plos": candidate_source(
        "plos/biomedical-articles", "https://plos.org/terms-of-use/",
        ["CC-BY-4.0"], text_field="article body prose",
        license_field="article-level license and exceptions", group_by="DOI",
        include=["original article prose"],
        exclude=["third-party figures", "restricted supplements", "patient narratives"],
        note="Verify each article and deduplicate against PMC by DOI; pin acquired snapshot."),
    "ebi_training": candidate_source(
        "embl-ebi/training", "https://www.ebi.ac.uk/about/faq/",
        ["CC-BY-4.0"], text_field="lesson prose",
        license_field="course and item rights", group_by="course and lesson",
        include=["licensed educational prose"],
        exclude=["third-party diagrams", "separately licensed examples", "patient data"],
        note="Verify course-level rights and version because the general policy has exceptions."),
    "open_book_history": candidate_source(
        "open-book-publishers/10.11647-OBP.0074",
        "https://www.openbookpublishers.com/books/10.11647/obp.0074",
        ["CC-BY-4.0"], text_field="Erik Ringmar author prose",
        license_field="publisher edition license", group_by="book edition and chapter",
        include=["author prose of 2019 edition"],
        exclude=["separately credited images", "external extracts", "reviews"],
        note="Pin edition file hash; publisher page lists CC BY 4.0 for the work."),
    "open_book_philosophy": candidate_source(
        "open-book-publishers/10.11647-OBP.0087",
        "https://www.openbookpublishers.com/books/10.11647/obp.0087",
        ["CC-BY-4.0"], text_field="Catherine Wilson author prose",
        license_field="publisher edition license", group_by="book edition and enquiry",
        include=["author prose of 2016 edition"],
        exclude=["separately credited images", "external extracts", "reviews"],
        note="Pin edition file hash; publisher page lists CC BY 4.0 for the work."),
    "programming_historian": candidate_source(
        "programming-historian/lessons", "https://programminghistorian.org/en/about",
        ["CC-BY-4.0"], text_field="lesson prose",
        license_field="lesson and asset rights", group_by="lesson and translation group",
        include=["human-authored licensed lesson prose"],
        exclude=["external images", "third-party excerpts", "unreviewed translated rights"],
        note="Pin lesson revision and verify each lesson's rights and author attribution."),
    "smithsonian": candidate_source(
        "smithsonian/open-access-metadata", "https://www.si.edu/openaccess/faq",
        ["CC0-1.0"], text_field="original cultural metadata",
        license_field="object-level CC0 designation", group_by="object ID",
        include=["explicitly CC0 metadata"],
        exclude=["non-CC0 media", "external description", "generated narrative"],
        note="Pin export; keep only records explicitly designated CC0."),
    "statsmodels": git_source(
        "statsmodels/statsmodels", "32fbed496782bde11235eba0d293ccf43887d1f5", "LICENSE.txt",
        "BSD-3-Clause", ["statsmodels/**/*.py", "docs/**/*.rst", "examples/**/*.py"],
        ["statsmodels/**/tests/results/**", "**/datasets/**"]),
    "sklearn": git_source(
        "scikit-learn/scikit-learn", "af6b2ded95bc87cde6f62a328260deaf922dcd43", "COPYING",
        "BSD-3-Clause", ["sklearn/**/*.py", "doc/**/*.rst", "examples/**/*.py"],
        ["sklearn/**/tests/data/**", "**/datasets/**"]),
    "sympy": git_source(
        "sympy/sympy", "81f462d5af0068abe0afc91b503134f3e0f4dbf1", "LICENSE",
        "BSD-3-Clause", ["sympy/stats/**/*.py", "sympy/**/tests/**/*.py", "doc/**/*.rst"],
        ["sympy/crypto/**", "**/test_external/**"]),
    "pytest": git_source(
        "pytest-dev/pytest", "9ccaf9df2ba287d92b4e25588ec7dbe7e1d34ebc", "LICENSE",
        "MIT", ["src/**/*.py", "testing/**/*.py", "doc/**/*.rst"],
        ["testing/**/data/**"]),
    "proptest": git_source(
        "proptest-rs/proptest", "16f810ab7d8d492ab61b5e868bf1dd413734382f", "LICENSE-MIT",
        "MIT", ["proptest/src/**/*.rs", "proptest/tests/**/*.rs", "README.md"],
        ["**/fixtures/**"]),
}


@dataclass(frozen=True)
class Family:
    name: str
    micros: int
    sources: tuple[str, ...]
    kind: str
    selection: str
    terms: tuple[str, ...] = ()
    extensions: tuple[str, ...] = ()
    language: str | None = None
    min_tokens: int = 16
    max_tokens: int = 8192
    extra_checks: tuple[str, ...] = ()

    def loader(self) -> dict:
        if self.kind == "code":
            return {"fim_rate": 0.25, "fim_spm_rate": 0.5, "fim_mode": "random",
                    "loss_mask_sidecar": ""}
        return {"fim_rate": 0.0, "loss_mask_sidecar": "lossmask" if self.kind == "paired" else ""}


CODE_ALGO = ("algorithms_python", "algorithms_cpp", "ac_library")
FORMAL = ("mathlib4", "lean4", "tla_modules", "z3")
LANGUAGE = ("tatoeba", "common_voice", "wikidata")
BIOMED = ("pmc_oa", "plos", "ebi_training")
HUMANITIES = ("open_book_history", "open_book_philosophy", "programming_historian", "smithsonian")
STATS = ("statsmodels", "sklearn", "sympy")
CORRECTION = ("pytest", "proptest", "sympy")

RECIPES = {
    "e24": (
        Family("e24_dynamic_programming", 280000, CODE_ALGO, "code", "DP recurrence and state transitions.",
               ("dynamic programming", "dp[", "memoization", "knapsack"), (".py", ".cpp", ".hpp", ".h", ".md")),
        Family("e24_graph_algorithms", 280000, CODE_ALGO, "code", "Graph algorithms and invariants.",
               ("graph", "dijkstra", "shortest path", "minimum spanning"), (".py", ".cpp", ".hpp", ".h", ".md")),
        Family("e24_data_structures", 220000, CODE_ALGO, "code", "Data structures and complexity bounds.",
               ("segment tree", "fenwick", "disjoint set", "binary indexed"), (".py", ".cpp", ".hpp", ".h", ".md")),
        Family("e24_complexity_optimization", 220000, CODE_ALGO, "code", "Human-authored explanations of complexity and optimizations.",
               ("complexity", "amortized", "asymptotic", "optimiz"), (".py", ".cpp", ".hpp", ".h", ".md")),
    ),
    "e25": (
        Family("e25_lean4_proofs", 350000, ("mathlib4", "lean4"), "code", "Lean 4 theorem statements and proofs.",
               ("theorem", "lemma", "by\n", "def "), (".lean", ".md")),
        Family("e25_type_theory", 250000, ("mathlib4", "lean4"), "code", "Types, inductive definitions and elaboration.",
               ("inductive", "instance", "universe", "type theory"), (".lean", ".md")),
        Family("e25_tla_specs", 200000, ("tla_modules",), "code", "TLA+ invariants and state transitions.",
               ("invariant", "variable", "next ==", "module"), (".tla", ".md")),
        Family("e25_smt_proofs", 200000, ("z3",), "code", "SMT constraints and proof-oriented examples.",
               ("smt", "solver", "unsat", "theorem"), (".cpp", ".h", ".md")),
    ),
    "e26": (
        Family("e26_spanish", 190000, LANGUAGE, "text", "Native Spanish sentences and original labels.", language="es", min_tokens=4, max_tokens=2048),
        Family("e26_french", 170000, LANGUAGE, "text", "Native French sentences and original labels.", language="fr", min_tokens=4, max_tokens=2048),
        Family("e26_german", 170000, LANGUAGE, "text", "Native German sentences and original labels.", language="de", min_tokens=4, max_tokens=2048),
        Family("e26_italian", 160000, LANGUAGE, "text", "Native Italian sentences and original labels.", language="it", min_tokens=4, max_tokens=2048),
        Family("e26_portuguese", 160000, LANGUAGE, "text", "Native Portuguese sentences and original labels.", language="pt", min_tokens=4, max_tokens=2048),
        Family("e26_polish", 150000, LANGUAGE, "text", "Native Polish sentences and original labels.", language="pl", min_tokens=4, max_tokens=2048),
    ),
    "e27": (
        Family("e27_japanese", 230000, LANGUAGE, "text", "Native Japanese sentences and original labels.", language="ja", min_tokens=4, max_tokens=2048),
        Family("e27_chinese", 230000, LANGUAGE, "text", "Native Chinese sentences and original labels.", language="zh", min_tokens=4, max_tokens=2048),
        Family("e27_korean", 190000, LANGUAGE, "text", "Native Korean sentences and original labels.", language="ko", min_tokens=4, max_tokens=2048),
        Family("e27_arabic", 180000, LANGUAGE, "text", "Native Arabic sentences and original labels.", language="ar", min_tokens=4, max_tokens=2048),
        Family("e27_hindi", 170000, LANGUAGE, "text", "Native Hindi sentences and original labels.", language="hi", min_tokens=4, max_tokens=2048),
    ),
    "e28": (
        Family("e28_clinical_literature", 300000, ("pmc_oa", "plos"), "text", "Non-identifying clinical research prose.",
               ("clinical", "trial", "patient cohort"), extra_checks=("no_phi", "article_license_and_exceptions")),
        Family("e28_pharmacology", 200000, ("pmc_oa", "plos", "ebi_training"), "text", "Drug mechanism and pharmacology education.",
               ("pharmacolog", "drug", "receptor"), extra_checks=("no_phi", "article_license_and_exceptions")),
        Family("e28_genomics", 180000, BIOMED, "text", "Genomics and variant interpretation prose.",
               ("genom", "gene", "variant"), extra_checks=("no_phi", "article_license_and_exceptions")),
        Family("e28_bioinformatics", 170000, BIOMED, "text", "Bioinformatics methods and interpretation.",
               ("bioinformatic", "sequence", "alignment"), extra_checks=("no_phi", "article_license_and_exceptions")),
        Family("e28_medical_education", 150000, ("ebi_training", "pmc_oa"), "text", "Evidence-aware life-science teaching material.",
               ("biology", "clinical", "training"), extra_checks=("no_phi", "article_license_and_exceptions")),
    ),
    "e29": (
        Family("e29_world_history", 350000, ("open_book_history", "programming_historian"), "text",
               "Historical arguments with citations and context.", ("history", "century", "empire"),
               extra_checks=("edition_and_asset_rights",)),
        Family("e29_philosophy", 200000, ("open_book_philosophy",), "text",
               "Human-authored conceptual arguments and methods.", ("philosoph", "ethics", "argument"),
               extra_checks=("edition_and_asset_rights",)),
        Family("e29_tutoring", 250000, ("programming_historian", "open_book_philosophy"), "text",
               "Original pedagogic explanations and worked lessons.", ("lesson", "learn", "explain"),
               extra_checks=("edition_and_asset_rights",)),
        Family("e29_cultural_metadata", 200000, ("smithsonian",), "text",
               "Original CC0 catalog descriptions without generated narrative.",
               extra_checks=("object_cc0_designation",)),
    ),
    "e30": (
        Family("e30_statistical_models", 300000, STATS, "code", "Estimation, uncertainty and diagnostics.",
               ("regression", "confidence interval", "model.fit", "statistic"), (".py", ".rst")),
        Family("e30_causal_inference", 200000, ("statsmodels", "sklearn"), "code",
               "Causal estimands, assumptions and evaluation.",
               ("causal", "treatment", "counterfactual", "instrumental"), (".py", ".rst")),
        Family("e30_data_pipelines", 250000, ("statsmodels", "sklearn"), "code",
               "Data preparation and model evaluation.",
               ("pipeline", "cross_validation", "dataframe", "preprocess"), (".py", ".rst")),
        Family("e30_probability", 250000, ("sympy", "statsmodels"), "code",
               "Probability and symbolic statistics.",
               ("probability", "distribution", "random variable", "stats"), (".py", ".rst")),
    ),
    "e31": (
        Family("e31_regression_assertions", 300000, ("pytest", "sympy"), "code",
               "Human-authored tests documenting failures and intended corrections.",
               ("assert", "regression", "raises"), (".py", ".rst"),
               extra_checks=("human_correction_provenance",)),
        Family("e31_property_tests", 250000, ("proptest", "pytest"), "code",
               "Property-based counterexamples and checks.",
               ("proptest", "property", "given", "assert"), (".rs", ".py", ".rst"),
               extra_checks=("human_correction_provenance",)),
        Family("e31_fix_pairs", 250000, CORRECTION, "paired",
               "A licensed before state and corresponding human-authored correction from the same file/work.",
               extensions=(".py", ".rs", ".rst"),
               extra_checks=("human_correction_provenance", "before_after_same_rights")),
        Family("e31_review_guidance", 200000, ("pytest", "sympy"), "text",
               "Original guidance on debugging, review and error recovery.",
               ("debug", "review", "error", "test"), (".rst",),
               extra_checks=("human_correction_provenance",)),
    ),
}


class RecipeError(ValueError):
    """Controlled error reason; never include untrusted text or paths."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RecipeError(reason)


def unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def reject_constant(_: str) -> None:
    raise RecipeError("non-finite JSON number")


def parse_json(raw: bytes | str) -> Any:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw, object_pairs_hook=unique_object, parse_float=Decimal,
                      parse_constant=reject_constant)


LEAK_PATTERNS = {
    "host path": re.compile(
        r"(?<![a-z0-9])[a-z]:[/\\]|\\\\|(?:^|[\s=(])//[\w.-]+/|file:/|"
        r"(?:^|[\s=(])~[/\\]|"
        r"/(?:home|users|root|mnt|media|private|var/tmp|tmp|etc|opt|srv|volumes)/|"
        r"(?:^|[/\\\s])\.\.[/\\]|(?:^|[/\\])\.(?:ssh|aws|env|codex|claude)(?:[/\\.]|$)", re.I),
    "private host": re.compile(
        r"\b(?:127\.\d+|10\.\d+|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b"
        r"|(?<![\w.])localhost\b|\[::1\]", re.I),
    "credential": re.compile(
        r"hf_(?!revisions\b)[a-z0-9]{6,}|gh[pousr]_[a-z0-9]{8,}|github_pat_[a-z0-9_]{8,}|"
        r"sk-(?:proj-)?[a-z0-9_-]{12,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
        r"\bbearer\s+\S+|(?:password|passwd|api[_-]?key|access[_-]?token|secret|hf_token)\s*[:=]"
        r"|https?://[^/\s]{1,255}@", re.I),
    "contact": re.compile(r"[\w.+-]{1,64}@[\w.-]{1,190}\.[a-z]{2,24}\b", re.I),
}
SENSITIVE_KEYS = {
    "password", "passwd", "secret", "apikey", "token", "accesstoken", "hftoken",
    "authorization", "privatekey", "username", "hostname", "localpath", "workdir",
    "rawdir", "sourcedir", "outdir", "evaldir", "scriptpath",
}


def local_identities() -> set[str]:
    values = {Path.home().name, socket.gethostname()}
    try:
        values.add(getpass.getuser())
    except (KeyError, OSError):
        pass
    return {s.casefold() for s in values if len(s) >= 4 and s.casefold() not in {"root", "user", "server"}}


IDENTITIES = local_identities()


def decoded_text(value: str) -> str:
    cleaned = unicodedata.normalize("NFKC", value)
    for _ in range(3):
        decoded = unicodedata.normalize("NFKC", unquote(cleaned))
        if decoded == cleaned:
            break
        cleaned = decoded
    require(not re.search(r"%[0-9a-fA-F]{2}", cleaned), "encoded metadata")
    return re.sub(r"[\u200b-\u200f\ufeff]", "", cleaned)


def scan_for_leaks(value: Any) -> None:
    """Scan decoded JSON keys and values, without reflecting suspect input."""
    if isinstance(value, dict):
        for key, item in value.items():
            require(isinstance(key, str), "invalid metadata key")
            normalized_key = decoded_text(key)
            require(re.sub("[^a-z0-9]", "", normalized_key.casefold()) not in SENSITIVE_KEYS,
                    "sensitive metadata key")
            scan_for_leaks(key)
            scan_for_leaks(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            scan_for_leaks(item)
    elif isinstance(value, str):
        cleaned = decoded_text(value)
        require(not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]", cleaned),
                "control character")
        lower = cleaned.casefold()
        require(not any(identity in lower for identity in IDENTITIES), "local identity")
        for label, pattern in LEAK_PATTERNS.items():
            require(not pattern.search(cleaned), f"leak detected ({label})")
        for match in re.finditer(r"\[([0-9a-fA-F:]+)\]|(?<![\w:])([0-9a-fA-F:]{3,})(?![\w:])", cleaned):
            candidate = match.group(1) or match.group(2)
            if ":" not in candidate:
                continue
            try:
                address = ipaddress.ip_address(candidate)
            except ValueError:
                continue
            require(not (address.is_private or address.is_loopback or address.is_link_local
                         or address.is_reserved), "leak detected (private host)")


def check_roots(node1: str, bucket: str) -> None:
    for root in (node1, bucket):
        require(isinstance(root, str) and re.fullmatch(r"(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)+", root)
                and ".." not in root and not root.endswith("."), "invalid POSIX root")
        scan_for_leaks(root)
    require(node1.startswith("/data/") and bucket.startswith("/bucket/"), "wrong output root")


def manifest_path(expert: str, family: Family, target: str, root: str) -> str:
    require(target in ("node1", "bucket"), "invalid target")
    folder = f"{expert}_packs" if target == "node1" else "data"
    return f"{root}/{folder}/{family.name}/manifest.json"


def render_mix(expert: str, target: str, root: str) -> bytes:
    entries = []
    for family in RECIPES[expert]:
        fields = {"name": family.name, "manifest": manifest_path(expert, family, target, root),
                  "weight": family.micros, **family.loader()}
        lines = []
        for key, value in fields.items():
            if key == "weight":
                require(type(value) is int and 0 < value <= 1_000_000, "invalid weight")
                literal = f"{value // 1_000_000}.{value % 1_000_000:06d}"
            else:
                literal = json.dumps(value, allow_nan=False)
            lines.append(f'    "{key}": {literal}')
        entries.append("  {\n" + ",\n".join(lines) + "\n  }")
    return ("[\n" + ",\n".join(entries) + "\n]\n").encode("utf-8")


def validate_mix(raw: bytes, expert: str, target: str, root: str) -> None:
    rows = parse_json(raw)
    families = RECIPES[expert]
    require(isinstance(rows, list) and len(rows) == len(families), "wrong family count")
    require(len(re.findall(rb'"weight"\s*:\s*[01]\.[0-9]{6}\s*[,}]', raw)) == len(rows),
            "weights need numeric six-decimal literals")
    total = Decimal(0)
    for row, family in zip(rows, families, strict=True):
        require(isinstance(row, dict) and set(row) == {"name", "manifest", "weight", *family.loader()},
                "wrong mix fields")
        require(row["name"] == family.name, "wrong family order")
        weight = row["weight"]
        require(isinstance(weight, Decimal) and weight.as_tuple().exponent == -6 and weight > 0,
                "invalid family weight")
        total += weight
        require(weight * 1_000_000 == family.micros, "family weight drift")
        require(row["manifest"] == manifest_path(expert, family, target, root), "wrong manifest path")
        for key, expected in family.loader().items():
            observed = row[key]
            if type(expected) is float:
                require(type(observed) is Decimal and observed == Decimal(str(expected)), "loader drift")
            else:
                require(type(observed) is type(expected) and observed == expected, "loader drift")
        scan_for_leaks(row)
    require(total == Decimal("1.000000"), "mix does not total 1.000000")


RECORD_FIELDS = (
    "family source_id revision doc_id group_id url raw_license license license_url "
    "notice_sha256 attribution provenance text num_tokens pii_redactions checks"
).split()
BASE_CHECKS = (
    "rights_at_revision", "file_or_work_license", "human_origin", "no_unlicensed_embeds",
    "pii_and_secrets", "topic_and_quality", "heldout_clean", "dedup_and_split",
)


def family_config(family: Family) -> dict:
    fields = list(RECORD_FIELDS)
    checks = list(BASE_CHECKS) + list(family.extra_checks)
    if family.extensions:
        fields.append("path")
        checks.append("headers_and_repository_agree")
    if family.language:
        fields.append("language")
        checks.extend(["language_verified", "translation_grouped"])
    if family.kind == "paired":
        fields.extend(["context", "context_revision", "target_revision", "context_url"])
        checks.append("authored_pair_same_rights")
    result = {
        "name": family.name, "weight_millionths": family.micros,
        "sources": list(family.sources), "kind": family.kind,
        "selection": family.selection, "match_any_casefold": list(family.terms),
        "extensions": list(family.extensions), "language": family.language,
        "min_tokens": family.min_tokens, "max_tokens": family.max_tokens,
        "required_fields": fields, "required_checks": checks,
        "writer": "build_midtrain_shards" if family.kind == "paired" else "v5.FamilyShardWriter with GroupSplitMixin",
        "writer_family": None if family.kind == "paired" else ("code" if family.kind == "code" else "open_licensed"),
        "manifest": f"{family.name}/manifest.json", "loader": family.loader(),
    }
    if family.kind != "paired":
        result["writer_sources"] = [
            {"name": key, "dataset_id": SOURCES[key]["dataset_id"],
             "revision": SOURCES[key]["revision"], "family": result["writer_family"],
             "provenance": "human", "licence_field": SOURCES[key]["license_field"]}
            for key in family.sources
        ]
    return result


def builder_config(expert: str) -> dict:
    families = RECIPES[expert]
    source_keys = sorted({key for family in families for key in family.sources})
    return {
        "schema": "orrery-wave4-corpus-recipe-v1", "expert": expert.upper(),
        "specialization": TITLES[expert], "tier": "32x1B", "wave": 4,
        "status": "candidate recipe; no corpus acquired or admitted",
        "sources": {key: SOURCES[key] for key in source_keys},
        "admission": {
            "input": "reviewed human document JSONL", "default": "reject",
            "require_immutable_source_revision": True,
            "license_scope": "each underlying file or work, including paired context and target",
            "require_single_allowed_license": True, "retain_attribution_and_notices": True,
            "reject": ["unknown or conflicting terms", "copyleft", "share-alike", "NC", "ND",
                       "no-training terms", "synthetic or model-authored content", "private traces",
                       "generated files", "unlicensed embeds", "personal or patient data"],
            "review": "Require independent evidence for every true check; keep original notices in a private ledger.",
            "routing": "One family per passage across the wave; match terms only propose candidates.",
            "dedup": "Exact normalized text SHA-256 and near-duplicate clusters before splitting and chunking",
            "validation_split": "First 64 bits of SHA-256(group_id UTF-8), big-endian, modulo 100 equals 0",
            "heldout": {
                "suites": EVAL_SUITES, "additional_candidates": EXTRA_EVAL_SUITES[expert],
                "word_ngram": 13, "exact_short": True, "before_tokenization": True,
                "blocked_hits": 0, "proof": "DECONTAMINATION-PROOF.json",
            },
        },
        "packing": {
            "tokenizer": "tok32k_ml_v2", "tokenizer_json_sha256": TOKENIZER_SHA256,
            "dtype": "uint16", "file_sep_token_id": 15, "eos_token_id": 2,
            "shard_tokens": 64_000_000,
            "body": {"code": "path + newline + text", "text": "text",
                     "paired": "context unsupervised, original correction supervised"},
            "token_count_includes_framing": True, "truncate": False,
            "adapter": "writer_input",
            "retain_private": ["source notices", "review and split evidence", "doc_meta parquet", "proof"],
            "staging_checks": ["complete", "verify_manifest", "check_doc_start_present",
                               "sidecar_specs_from_manifest", "decoded_shard_leak_scan"],
        },
        "families": [family_config(family) for family in families],
    }


BY_NAME = {family.name: family for families in RECIPES.values() for family in families}


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def normalized_license(source_id: str, raw: str) -> str:
    if source_id == "proptest" and raw in {"MIT OR Apache-2.0", "Apache-2.0 OR MIT"}:
        return "MIT"
    return raw


def source_revision_valid(source: dict) -> bool:
    revision = source["revision"]
    kind = source["revision_kind"]
    return (isinstance(revision, str) and re.fullmatch(
        r"[0-9a-f]{40}" if kind == "git_sha1" else r"[0-9a-f]{64}", revision) is not None
        and (kind != "snapshot_sha256" or is_sha256(source["rights_evidence_sha256"])))


def glob_matches(path: str, pattern: str) -> bool:
    """Treat **/ as zero or more directory levels in repository globs."""
    choices = {pattern}
    while True:
        expanded = choices | {choice.replace("**/", "", 1) for choice in choices if "**/" in choice}
        if expanded == choices:
            break
        choices = expanded
    return any(fnmatch.fnmatchcase(path, choice) for choice in choices)


@contextmanager
def pin_overrides(path: Path | None):
    """Use operator-supplied snapshot hashes inside this call, restoring the registry on exit."""
    if path is None:
        yield
        return
    pins = parse_json(read_json_bytes(path))
    require(isinstance(pins, dict) and pins, "expected source pins object")
    original = {}
    for key, record in pins.items():
        require(key in SOURCES and SOURCES[key]["revision_kind"] == "snapshot_sha256",
                "pin targets unknown or immutable source")
        require(isinstance(record, dict) and set(record) == {"revision", "rights_evidence_sha256"}
                and is_sha256(record["revision"]) and is_sha256(record["rights_evidence_sha256"]),
                "invalid source pin")
        original[key] = SOURCES[key]
    try:
        for key, record in pins.items():
            SOURCES[key] = {**SOURCES[key], **record, "revision_required_before_ingestion": False}
        yield
    finally:
        SOURCES.update(original)


def validate_record(row: dict) -> None:
    """Fail-closed shape and evidence preflight; it cannot itself certify a true attestation."""
    require(isinstance(row, dict) and isinstance(row.get("family"), str), "missing family")
    family = BY_NAME.get(row["family"])
    require(family is not None, "unknown family")
    spec = family_config(family)
    require(set(row) == set(spec["required_fields"]), "missing or extra row fields")
    scan_for_leaks(row)
    for key in set(row) - {"checks", "num_tokens", "pii_redactions"}:
        require(isinstance(row[key], str) and bool(row[key].strip()), "empty or invalid field")
    require(row["source_id"] in family.sources, "source not admitted for family")
    source = SOURCES[row["source_id"]]
    require(source_revision_valid(source) and row["revision"] == source["revision"],
            "source revision not pinned")
    require(row["provenance"] == "human", "non-human or unknown provenance")
    observed = normalized_license(row["source_id"], row["raw_license"])
    require(row["license"] in source["license_allowlist"] and observed == row["license"],
            "license not admitted")
    require(is_sha256(row["notice_sha256"]), "missing notice digest")
    for key in (("url", "license_url", "context_url") if family.kind == "paired" else ("url", "license_url")):
        url = urlsplit(row[key])
        require(url.scheme == "https" and url.hostname and not url.username and not url.password
                and not url.query and not re.search(r"[\s\\]", row[key]), "invalid evidence URL")
    checks = row["checks"]
    require(isinstance(checks, dict) and set(checks) == set(spec["required_checks"])
            and all(flag is True for flag in checks.values()), "missing or failed review")
    require(type(row["num_tokens"]) is int and family.min_tokens <= row["num_tokens"] <= family.max_tokens,
            "document outside token window")
    require(type(row["pii_redactions"]) is int and row["pii_redactions"] >= 0, "missing PII count")
    text = row["text"]
    context = row.get("context", "")
    joined = (context + "\n" + text).casefold()
    require(not family.terms or any(term in joined for term in family.terms), "missing topic signal")
    if family.language:
        require(row["language"] == family.language, "wrong language")
    if family.extensions:
        path = row["path"]
        parts = path.casefold().split("/")
        require(not path.startswith("/") and "\\" not in path and ":" not in path
                and not set(parts) & {"", ".", "..", "vendor", "third_party", "generated", "node_modules"}
                and path.casefold().endswith(family.extensions), "unsafe source path")
        require(any(glob_matches(path, pattern) for pattern in source["include"])
                and not any(glob_matches(path, pattern) for pattern in source["exclude"]),
                "source-specific path exclusion")
        for header in re.findall(r"spdx-license-identifier:\s*([^\r\n]*)", context + "\n" + text, re.I):
            header_license = normalized_license(row["source_id"], header.strip().removesuffix("*/").strip())
            require(header_license == row["license"], "conflicting file license")
    require(not re.search(r"GNU (?:Affero |Lesser )?General Public License|"
                          r"licensed under (?:the )?(?:A?GPL|LGPL|MPL|CC-BY-(?:SA|N[CD]))\b|"
                          r"not for (?:commercial use|(?:AI |model )?training)", joined, re.I),
            "conflicting work terms")
    if family.kind == "paired":
        require(re.fullmatch(r"[0-9a-f]{40}", row["context_revision"]) is not None
                and row["context_revision"] != row["target_revision"]
                and row["target_revision"] == source["revision"], "invalid correction revisions")
        repo = source["dataset_id"].removeprefix("github/")
        require(row["context_url"] == f"https://github.com/{repo}/blob/{row['context_revision']}/{row['path']}"
                and row["url"] == f"https://github.com/{repo}/blob/{row['target_revision']}/{row['path']}",
                "correction URL and revision mismatch")
        require(text.strip() not in context, "target copied into context")


class GroupSplitMixin:
    """Keep every revision, translation or work group entirely in one split."""

    @staticmethod
    def _is_val(doc_id: str) -> bool:
        group, separator, item = doc_id.partition(":")
        require(is_sha256(group) and separator and is_sha256(item), "bad grouped document ID")
        return int(group[:16], 16) % 100 == 0


def writer_input(row: dict) -> tuple[str, dict]:
    validate_record(row)
    family = BY_NAME[row["family"]]
    group = hashlib.sha256(row["group_id"].encode("utf-8")).hexdigest()
    item = hashlib.sha256((row["source_id"] + "\0" + row["doc_id"]).encode("utf-8")).hexdigest()
    document_id = f"{group}:{item}"
    split = "val" if GroupSplitMixin._is_val(document_id) else "train"
    if family.kind == "paired":
        return split, {"segments": [
            {"text": row["context"], "supervised": False},
            {"text": row["text"], "supervised": True},
        ]}
    result = {"doc_id": document_id, "source_id": row["source_id"], "url": row["url"],
              "licence": row["license"], "family": family_config(family)["writer_family"],
              "text": row["text"], "path": row.get("path"), "pii_redactions": row["pii_redactions"]}
    return split, result


def confined(path: Path) -> Path:
    path = path if path.is_absolute() else LANE / path
    require(path.is_relative_to(LANE) and ".." not in path.parts, "path outside lane")
    current = LANE
    for part in path.relative_to(LANE).parts:
        current /= part
        require(":" not in part and not current.is_symlink(), "redirected path")
        if current.exists():
            require(not getattr(current.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
                    "redirected path")
    require(path.resolve().is_relative_to(LANE), "resolved path outside lane")
    return path


def regular_file(path: Path) -> Path:
    path = confined(path)
    require(path.is_file() and path.stat().st_nlink == 1, "missing or linked file")
    return path


def read_json_bytes(path: Path) -> bytes:
    require(path.suffix == ".json", "expected JSON metadata")
    with regular_file(path).open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    require(len(raw) <= 8 * 1024 * 1024, "metadata too large")
    return raw


def check_records(path: Path) -> int:
    require(path.suffix == ".jsonl", "expected JSONL metadata")
    count = 0
    with regular_file(path).open("rb") as stream:
        while line := stream.readline(4 * 1024 * 1024 + 1):
            count += 1
            try:
                require(len(line) <= 4 * 1024 * 1024, "record too large")
                writer_input(parse_json(line))
            except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
                raise RecipeError(f"record {count} failed admission") from None
    require(count > 0, "empty record set")
    return count


def compile_configs(node1: str, bucket: str) -> dict[str, bytes]:
    check_roots(node1, bucket)
    configs = {}
    for expert, families in RECIPES.items():
        require(sum(f.micros for f in families) == 1_000_000, "invalid expert mix")
        builder = builder_config(expert)
        raw = (json.dumps(builder, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        scan_for_leaks(parse_json(raw))
        configs[f"builders/{expert}_builder.json"] = raw
        for target, root in (("node1", node1), ("bucket", bucket)):
            raw = render_mix(expert, target, root)
            validate_mix(raw, expert, target, root)
            configs[f"{target}/{expert}_families_{target}.json"] = raw
    return configs


def write_configs(out_dir: Path, node1: str = NODE1_ROOT, bucket: str = BUCKET_ROOT,
                  *, check: bool = False) -> int:
    """Preflight all 24 files, then write only inside a dedicated lane directory."""
    out = confined(out_dir)
    require(out != LANE, "select dedicated output directory")
    configs = compile_configs(node1, bucket)
    for relative in configs:
        path = confined(out / relative)
        if path.exists():
            regular_file(path)
    for subdir in ("builders", "node1", "bucket"):
        folder = out / subdir
        if folder.exists():
            require(all(p.relative_to(out).as_posix() in configs for p in folder.iterdir()),
                    "unexpected generated config file")
    if not check:
        out.mkdir(parents=True, exist_ok=True)
        staged = {}
        try:
            for relative, data in configs.items():
                path = out / f".{uuid4().hex}.json"
                with path.open("xb") as stream:
                    staged[relative] = path
                    stream.write(data)
                require(read_json_bytes(path) == data, "staged byte mismatch")
            for relative, path in staged.items():
                destination = out / relative
                destination.parent.mkdir(exist_ok=True)
                path.replace(destination)
        finally:
            for path in staged.values():
                path.unlink(missing_ok=True)
    for relative, data in configs.items():
        raw = read_json_bytes(out / relative)
        require(raw == data, "generated config drift")
    return len(configs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="lane-relative output directory")
    parser.add_argument("--node1-root", default=NODE1_ROOT, help="portable Node1 /data root")
    parser.add_argument("--bucket-root", default=BUCKET_ROOT, help="mounted HF bucket root")
    parser.add_argument("--pins", type=Path, help="lane-local JSON with snapshot SHA-256 and rights evidence SHA-256")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify generated files without writing")
    mode.add_argument("--check-records", type=Path, metavar="JSONL", help="admit reviewed normalized records")
    mode.add_argument("--scan", type=Path, metavar="JSON", help="scan decoded JSON metadata for leaks")
    args = parser.parse_args(argv)
    try:
        with pin_overrides(args.pins):
            if args.check_records is not None:
                print(f"Validated {check_records(args.check_records)} reviewed records.")
            elif args.scan is not None:
                scan_for_leaks(parse_json(read_json_bytes(args.scan)))
                print("Portable JSON leak scan passed.")
            else:
                count = write_configs(args.out_dir, args.node1_root, args.bucket_root, check=args.check)
                print(f"Verified {count} configs for E24-E31; all 16 mixes total 1.000000.")
        return 0
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError) as exc:
        message = str(exc) if isinstance(exc, RecipeError) else type(exc).__name__
        print(f"Validation failed: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
