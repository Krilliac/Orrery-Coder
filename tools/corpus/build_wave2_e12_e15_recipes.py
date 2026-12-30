"""Offline Wave 2 recipe compiler and preflight. No trainer imports or remote I/O."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
from dataclasses import dataclass
from decimal import Decimal
import getpass
import hashlib
import json
from pathlib import Path
import re
import socket
import stat
import sys
import unicodedata
from urllib.parse import unquote, urlsplit
from typing import Any
from uuid import uuid4

LANE = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = Path("configs/wave2_e12_e15")
NODE1_DATA = "/data/orrery/moe-16x1"
BUCKET_ROOT = "/bucket/moe-16x1-v1"
TOKENIZER_SHA256 = "4fd99c5408976bba5de83b7ad31ea21c2fecdf97e0e82b9916ebf497899166ba"
EVAL_SUITES = (
    "apps arc_challenge arc_easy bfcl boolq codecontests cruxeval ds1000 hellaswag "
    "humaneval humaneval_plus intercode lambada livecodebench mbpp mbpp_plus "
    "mcp_universe multipl_e nl2bash nl2sh_alfa piqa shio tau2 winogrande"
).split()
CODE_LICENSES = ("Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MIT", "CC0-1.0")
TEXT_LICENSES = ("CC-BY-4.0", "CC0-1.0")
CC_BY_LABEL = "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/"
TITLES = {
    "e12": "Mobile & Cross-Platform UI",
    "e13": "Hard Sciences & Engineering",
    "e14": "Creative Writing & Dialogue",
    "e15": "Strict Formatting & RAG Grounding",
}


def source(dataset: str, revision: str, glob: str, *, code: bool = False,
           commit: bool = False) -> dict:
    """Registry pins identify candidate snapshots, never blanket rights to their contents."""
    return {
        "dataset_id": dataset, "revision": revision, "file_glob": glob,
        "text_field": "new_contents" if commit else "text",
        "path_field": ("new_file" if commit else "metadata.path") if code else None,
        "license_field": "license" if commit else "metadata.license",
        "license_allowlist": list(CODE_LICENSES if code else TEXT_LICENSES),
        "group_by": "upstream repository" if code else "canonical work or edition group",
    }


# Pins from the local v5 registry and the CommitPackFT and Stack v2 pack
# manifests. Reuse upstream rows, never mixed-license packs.
SOURCES = {
    "commit": source("bigcode/commitpackft", "fc56fe33c030c6daa414c2b112c932b8eed085e6",
                     "**/*.jsonl", code=True, commit=True),
    "stack": source("common-pile/stackv2_edu_filtered", "c354dbe88469a1153e97c6a63ac50591849654de",
                    "stack-edu-*.json.gz", code=True),
    "arxiv": source("common-pile/arxiv_papers_filtered", "033cf7f53f9b348deec868c1a5a48484f3ee9e52",
                    "arxiv-papers-*.json.gz"),
    "doab": source("common-pile/doab_filtered", "defb24ca72ef6aba6ce0228b669eec06dcfbffbc",
                   "doab-*.json.gz"),
    "pressbooks": source("common-pile/pressbooks_filtered", "1a1d3b50d77f834370f8eb4c0d174668dd1676bb",
                         "pressbooks-*.json.gz"),
    "libretexts": source("common-pile/libretexts_filtered", "70388bca52b4a93515e14b1d56618fd7944988fd",
                         "libretexts-*.json.gz"),
}
CODE = ("stack", "commit")
BOOKS = ("pressbooks", "doab", "libretexts")
SCIENCE = BOOKS + ("arxiv",)


@dataclass(frozen=True)
class Family:
    name: str
    micros: int
    sources: tuple[str, ...]
    kind: str
    match: str  # pipe-separated literal alternatives, matched after case folding
    selection: str
    extensions: tuple[str, ...] = ()
    min_tokens: int = 64
    max_tokens: int = 8192

    @property
    def masked(self) -> bool:
        return self.kind not in ("code", "text")

    def loader(self) -> dict:
        if self.kind == "code":
            return dict(fim_rate=0.25, fim_spm_rate=0.5, fim_mode="random", loss_mask_sidecar="")
        return dict(fim_rate=0.0, loss_mask_sidecar="lossmask" if self.masked else "")


RECIPES = {
    "e12": (
        Family("e12_flutter_dart", 240000, CODE, "code", "package:flutter/|buildcontext|statefulwidget",
               "Flutter widget trees, state, layout and navigation in Dart.", (".dart",)),
        Family("e12_swift_ui", 190000, CODE, "code", "swiftui|uikit|uiviewcontroller",
               "SwiftUI views and UIKit lifecycle or accessibility.", (".swift",)),
        Family("e12_kotlin_android", 210000, CODE, "code", "androidx.compose|@composable|android.view",
               "Kotlin Android layouts, Jetpack Compose state and semantics.", (".kt", ".kts")),
        Family("e12_react_native", 200000, CODE, "code", "react-native|accessibilityrole",
               "React Native screens, platform-specific components and gestures.", (".js", ".jsx", ".ts", ".tsx")),
        Family("e12_css_a11y", 160000, CODE, "code", "aria-|:focus|prefers-reduced-motion|forced-colors|@media",
               "Responsive CSS, keyboard focus, ARIA and reduced motion.", (".css", ".scss", ".html", ".jsx", ".tsx")),
    ),
    "e13": (
        Family("e13_physics", 230000, SCIENCE, "text", "mechanics|momentum|thermodynamic|electromagnetic|quantum",
               "Physics derivations with units, assumptions and boundary conditions."),
        Family("e13_chemistry", 170000, BOOKS, "text", "stoichiometr|molecular orbital|chemical equilibrium|enthalpy",
               "Conceptual chemistry, bonding and balanced equations. Exclude experimental protocols."),
        Family("e13_biology", 150000, BOOKS, "text", "ecology|ecosystem|biodiversity|natural selection|food web",
               "Non-procedural biology, ecology and evolution. Exclude laboratory and clinical protocols."),
        Family("e13_ee_dsp", 230000, SCIENCE, "text", "impedance|fourier|digital signal|sampling theorem|filter design",
               "EE circuit analysis and DSP, frequency response, sampling and filters."),
        Family("e13_scientific_computing", 220000, SCIENCE, "text",
               "numerical method|finite element|numerical stability|finite difference|convergence rate",
               "Scientific computing, discretization, error analysis and convergence checks."),
    ),
    "e14": (
        Family("e14_fiction", 280000, BOOKS, "text", "chapter |short story|novella|fiction",
               "Complete human-authored scenes. Exclude criticism and third-party excerpts without separate rights."),
        Family("e14_dialogue", 220000, BOOKS, "text", "dialogue|said |asked |replied |scene ",
               "Preserve alternating speakers, punctuation and stage directions in dramatic dialogue."),
        Family("e14_worldbuilding", 170000, BOOKS, "text", "worldbuilding|world-building|mythology|fantasy|fictional",
               "Keep settings, social rules and consistent character or place references together."),
        Family("e14_style_tone", 170000, BOOKS, "continuation", "tone|register|voice|point of view|style",
               "Pair an author's style or tone direction with their own worked example. Never generate a rewrite."),
        Family("e14_conversational_prose", 160000, BOOKS, "text", "conversation|interview|letters|correspondence",
               "Published conversational essays or correspondence with explicit rights and privacy review."),
    ),
    "e15": (
        Family("e15_json_schema", 200000, CODE, "json", "json schema|$schema|application/json",
               "Exact JSON example paired with its JSON Schema. Reject duplicate keys, extras and prose wrappers."),
        Family("e15_xml_schema", 130000, CODE, "xml", "xml schema|xmlns:|xs:schema|xsd:",
               "Validate XML against the accompanying XSD offline. Disable DTD, entities and network resolution."),
        Family("e15_yaml_schema", 120000, CODE, "yaml", "yaml|openapi:|json schema|$schema",
               "One safe YAML document validated against its schema. Refuse duplicate keys, tags and aliases."),
        Family("e15_long_context", 300000, SCIENCE, "synthesis", "summary|conclusion|synthesis|discussion",
               "Source sections followed by their original synthesis. Exclude answer copies from context.",
               min_tokens=8192, max_tokens=16384),
        Family("e15_citation_faithfulness", 250000, SCIENCE, "citation", "references|bibliography|[1]|cited",
               "Retain authored numeric citations and source passages. Verify every claim against cited evidence.",
               min_tokens=512, max_tokens=16384),
    ),
}


class RecipeError(ValueError):
    """Validation error containing only a controlled, non-sensitive reason."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RecipeError(reason)


def unique_object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def reject_constant(_: str) -> None:
    raise RecipeError("non-finite JSON number")


def parse_json(raw: bytes | str) -> Any:
    """Decode before scanning so escaped separators and token prefixes cannot hide."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw, object_pairs_hook=unique_object, parse_float=Decimal,
                      parse_constant=reject_constant)


LEAK_PATTERNS = {
    "host path": re.compile(
        r"(?<![a-z0-9])[a-z]:[/\\]|\\\\|(?:^|[\s=(])//[\w.-]+/|file:/|(?:^|[\s=(])~[/\\]|"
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
    "password", "passwd", "secret", "apikey", "token", "accesstoken", "hftoken", "authorization",
    "privatekey", "username", "hostname", "localpath", "workdir", "rawdir", "sourcedir", "outdir",
    "evaldir", "scriptpath",
}


def local_identities() -> set[str]:
    values = {Path.home().name, socket.gethostname()}
    try:
        values.add(getpass.getuser())
    except (KeyError, OSError):
        pass
    return {s.casefold() for s in values if len(s) >= 4 and s.casefold() not in {"root", "user", "server"}}


IDENTITIES = local_identities()


def scan_for_leaks(value: Any) -> None:
    """Fail on decoded metadata, including keys. Do not reflect suspect input into logs."""
    if isinstance(value, dict):
        for k, v in value.items():
            require(re.sub("[^a-z0-9]", "", k.casefold()) not in SENSITIVE_KEYS, "sensitive metadata key")
            scan_for_leaks(k)
            scan_for_leaks(v)
    elif isinstance(value, list):
        for item in value:
            scan_for_leaks(item)
    elif isinstance(value, str):
        text = unicodedata.normalize("NFKC", unquote(value))
        text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
        require(not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]", text), "control character")
        lower = text.casefold()
        require(not any(s in lower for s in IDENTITIES), "local identity")
        for category, pattern in LEAK_PATTERNS.items():
            require(not pattern.search(text), f"leak detected ({category})")


def check_roots(node1: str, bucket: str) -> None:
    for root in (node1, bucket):
        require(re.fullmatch(r"(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)+", root) is not None, "invalid POSIX root")
        require(".." not in root and not root.endswith("."), "invalid root component")
    require(not node1.startswith("/bucket/") and node1 != "/bucket", "Node1 requires a local data root")
    require(bucket.startswith("/bucket/"), "bucket root must be mounted below /bucket")
    scan_for_leaks(bucket)
    # An explicit operator-selected Node1 data root is private. It never goes to the bucket.
    require(not LEAK_PATTERNS["credential"].search(node1), "credential in Node1 root")


def manifest_path(expert: str, family: Family, target: str, root: str) -> str:
    require(target in ("node1", "bucket"), "invalid target")
    folder = f"{expert}_packs" if target == "node1" else "data"
    return f"{root}/{folder}/{family.name}/manifest.json"


def render_mix(expert: str, target: str, root: str) -> bytes:
    """Give the trainer JSON numbers with fixed scale, without converting through float."""
    entries = []
    for family in RECIPES[expert]:
        fields = {"name": family.name, "manifest": manifest_path(expert, family, target, root),
                  "weight": family.micros, **family.loader()}
        lines = []
        for key, value in fields.items():
            if key == "weight":
                require(type(value) is int and 0 < value <= 1_000_000, "invalid weight in millionths")
                literal = f"{value // 1_000_000}.{value % 1_000_000:06d}"
            else:
                literal = json.dumps(value, allow_nan=False)
            lines.append(f'    "{key}": {literal}')
        entries.append("  {\n" + ",\n".join(lines) + "\n  }")
    return ("[\n" + ",\n".join(entries) + "\n]\n").encode()


def validate_mix(raw: bytes, expert: str, target: str, root: str) -> None:
    rows = parse_json(raw)
    families = RECIPES[expert]
    require(isinstance(rows, list) and len(rows) == len(families), "wrong number of families")
    require(len(re.findall(rb'"weight"\s*:\s*[01]\.[0-9]{6}\s*[,}]', raw)) == len(rows),
            "weights must be numeric literals with six decimal places")
    total = Decimal(0)
    seen = set()
    for row, f in zip(rows, families):
        require(isinstance(row, dict) and row.get("name") == f.name and f.name not in seen,
                "missing, duplicate or unexpected family")
        seen.add(f.name)
        weight = row.get("weight")
        require(isinstance(weight, Decimal) and weight.as_tuple().exponent == -6 and weight > 0,
                "invalid family weight")
        total += weight
        require(row.get("manifest") == manifest_path(expert, f, target, root), "unexpected manifest path")
        # Only the exact, reconstructed Node1 manifest value is exempt from the portable path rule.
        scan_for_leaks({k: v for k, v in row.items() if k != "manifest"} if target == "node1" else row)
        overrides = {k: v for k, v in row.items() if k not in ("name", "manifest", "weight")}
        require(overrides == f.loader() and not any(isinstance(v, bool) for v in overrides.values()),
                "loader overrides differ from recipe")
    require(total == Decimal("1.000000"), "mix must sum to 1.000000")
    require(all(row["weight"] * 1_000_000 == f.micros for row, f in zip(rows, families)), "mix drift")


RECORD_FIELDS = ("family source_id revision doc_id group_id url raw_license license license_url "
                 "notice_sha256 attribution provenance text num_tokens pii_redactions checks").split()
REVIEW = ["rights_and_training_terms", "human_origin", "no_unlicensed_embeds", "pii_and_secrets",
          "topic_and_quality", "heldout_24_clean", "dedup_and_split"]


def family_config(f: Family) -> dict:
    checks = list(REVIEW)
    fields = list(RECORD_FIELDS)
    if f.kind == "code":
        fields.append("path")
        checks.append("headers_and_repository_agree")
    if f.masked:
        fields.append("context")
        checks.append("authored_pair_same_rights")
    if f.kind in ("json", "xml", "yaml"):
        fields.append("schema_sha256")
        checks.append(f"offline_{f.kind}_schema_exact")
    if f.kind == "citation":
        fields.append("evidence")
        checks.append("claim_entailment")
    if f.kind == "synthesis":
        checks.append("multi_section_grounding")
    spec = {
        "name": f.name, "weight_millionths": f.micros, "sources": list(f.sources),
        "kind": f.kind, "selection": f.selection, "match_any_casefold": f.match.split("|"),
        "extensions": list(f.extensions), "min_tokens": f.min_tokens, "max_tokens": f.max_tokens,
        "required_fields": fields, "required_checks": checks,
        "writer": "build_midtrain_shards" if f.masked else "v5.FamilyShardWriter with GroupSplitMixin",
        "writer_family": None if f.masked else ("code" if f.kind == "code" else "open_licensed"),
        "manifest": f"{f.name}/manifest.json", "loader": f.loader(),
    }
    if not f.masked:
        spec["writer_sources"] = [
            dict(name=key, dataset_id=SOURCES[key]["dataset_id"], revision=SOURCES[key]["revision"],
                 family=spec["writer_family"], provenance="human", licence_field=SOURCES[key]["license_field"])
            for key in f.sources
        ]
    return spec


def builder_config(expert: str) -> dict:
    families = RECIPES[expert]
    sources = sorted({key for f in families for key in f.sources})
    return {
        "schema": "orrery-wave2-corpus-recipe-v1", "expert": expert.upper(),
        "specialization": TITLES[expert], "tier": "16x1B", "wave": 2,
        "sources": {key: SOURCES[key] for key in sources},
        "admission": {
            "input": "reviewed human document JSONL", "default": "reject",
            "license_scope": "underlying file or work including context, targets and excerpts",
            "raw_license_aliases": {CC_BY_LABEL: "CC-BY-4.0"},
            "require_single_allowed_license": True, "retain_attribution_and_notices": True,
            "reject": ["unknown or conflicting terms", "copyleft", "share-alike", "NC", "ND",
                       "no-training terms", "synthetic", "private traces", "generated or vendor files"],
            "review": "Require true for every named check. Keep evidence and original notices in a private ledger.",
            "routing": "One family per source passage across the wave. Use match terms for recall then review.",
            "dedup": "Exact normalized body SHA-256 and near-duplicate cluster before splitting and chunking",
            "validation_split": "First 64 bits of SHA-256(group_id UTF-8) as big-endian integer modulo 100 equals 0",
            "heldout": {"suites": EVAL_SUITES, "word_ngram": 13, "exact_short": True,
                        "before_tokenization": True, "blocked_hits": 0, "proof": "DECONTAMINATION-PROOF.json"},
        },
        "packing": {
            "tokenizer": "tok32k_ml_v2", "tokenizer_json_sha256": TOKENIZER_SHA256,
            "dtype": "uint16", "file_sep_token_id": 15, "eos_token_id": 2, "shard_tokens": 64000000,
            "body": {"code": "path + newline + text", "text": "text",
                     "paired": "context (unsupervised) then original text (supervised)"},
            "token_count_includes_framing": True, "truncate": False,
            "adapter": "writer_input",
            "retain_private": ["source notices", "review and split evidence", "doc_meta parquet", "proof"],
            "staging_checks": ["complete", "verify_manifest", "check_doc_start_present",
                               "sidecar_specs_from_manifest", "decoded_shard_leak_scan"],
        },
        "families": [family_config(f) for f in families],
    }


BY_NAME = {f.name: f for families in RECIPES.values() for f in families}


def digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def check_yaml(text: str) -> None:
    """One bounded YAML syntax tree with unique string keys and no explicit tags or anchors."""
    try:
        import yaml
    except ImportError:
        raise RecipeError("PyYAML is required for YAML record preflight") from None
    try:
        depth = 0
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            require(not getattr(event, "anchor", None) and not getattr(event, "tag", None), "YAML tag or anchor")
            if isinstance(event, yaml.events.CollectionStartEvent):
                depth += 1
                require(depth <= 64, "YAML nesting limit")
            if isinstance(event, yaml.events.CollectionEndEvent):
                depth -= 1
        root = yaml.compose(text, Loader=yaml.SafeLoader)
        require(root is not None, "empty YAML")
        stack = [root]
        while stack:
            node = stack.pop()
            if isinstance(node, yaml.MappingNode):
                keys = set()
                for key, value in node.value:
                    require(key.tag == "tag:yaml.org,2002:str" and key.value not in keys, "invalid YAML key")
                    keys.add(key.value)
                    stack.append(value)
            elif isinstance(node, yaml.SequenceNode):
                stack.extend(node.value)
            else:
                scan_for_leaks(node.value)
    except yaml.YAMLError:
        raise RecipeError("invalid YAML target") from None


def validate_record(row: dict) -> None:
    """Preflight one normalized row. Review attestations come from independent upstream gates."""
    require(isinstance(row, dict) and isinstance(row.get("family"), str), "missing family")
    f = BY_NAME.get(row["family"])
    require(f is not None, "unknown family")
    spec = family_config(f)
    require(set(row) == set(spec["required_fields"]), "missing or extra row fields")
    scan_for_leaks(row)
    for key in set(row) - {"checks", "num_tokens", "pii_redactions", "evidence"}:
        require(isinstance(row[key], str) and bool(row[key].strip()), "empty or invalid field")
    require(row["source_id"] in f.sources, "source not admitted for this family")
    src = SOURCES[row["source_id"]]
    require(row["revision"] == src["revision"], "unpinned revision")
    require(row["provenance"] == "human", "non-human or unknown origin")
    license_id = row["license"]
    observed = "CC-BY-4.0" if row["raw_license"] == CC_BY_LABEL else row["raw_license"]
    require(license_id in src["license_allowlist"] and license_id == observed, "license not admitted")
    require(digest(row["notice_sha256"]), "missing notice digest")
    for key in ("url", "license_url"):
        uri = urlsplit(row[key])
        require(uri.scheme == "https" and uri.hostname and not uri.username and not uri.password
                and not uri.query and not re.search(r"[\s\\]", row[key]), "invalid evidence URL")
    checks = row["checks"]
    require(isinstance(checks, dict) and set(checks) == set(spec["required_checks"])
            and all(flag is True for flag in checks.values()), "missing or failed review")
    require(type(row["num_tokens"]) is int and f.min_tokens <= row["num_tokens"] <= f.max_tokens,
            "document outside token window")
    require(type(row["pii_redactions"]) is int and row["pii_redactions"] >= 0, "missing PII gate count")
    body, context = row["text"], row.get("context", "")
    combined = (context + "\n" + body).casefold()
    require(any(term in combined for term in spec["match_any_casefold"]), "missing topic signal")
    if f.kind == "code":
        path = row["path"]
        require(not path.startswith("/") and "\\" not in path and ":" not in path
                and not set(path.casefold().split("/")) & {"", ".", "..", "vendor", "generated", "node_modules"}
                and path.casefold().endswith(f.extensions), "unexpected source path")
        for header in re.findall(r"spdx-license-identifier:\s*([^\r\n]*)", body, re.I):
            require(header.strip().removesuffix("*/").strip() == license_id, "conflicting file license")
        require(not re.search(r"GNU (?:Affero |Lesser )?General Public License|"
                              r"licensed under (?:the )?(?:A?GPL|LGPL|MPL|CC-BY-(?:SA|N[CD]))\b|"
                              r"not for (?:commercial use|(?:AI |model )?training)", body, re.I),
                "conflicting file terms")
    if f.masked:
        require(body.strip() not in context, "target copied into context")
    if "schema_sha256" in row:
        require(digest(row["schema_sha256"]), "missing schema digest")
        if f.kind == "json":
            scan_for_leaks(parse_json(body))
        elif f.kind == "yaml":
            check_yaml(body)
        elif f.kind == "xml":
            from xml.etree import ElementTree

            require("<!DOCTYPE" not in body.upper() and "<!ENTITY" not in body.upper(), "unsafe XML declaration")
            try:
                tree = ElementTree.fromstring(body)
            except ElementTree.ParseError:
                raise RecipeError("invalid XML target") from None
            for element in tree.iter():
                scan_for_leaks([element.text, element.tail, element.attrib])
    if f.kind == "citation":
        evidence = row["evidence"]
        citations = set(re.findall(r"\[([1-9][0-9]*)\]", body))
        require(isinstance(evidence, dict) and citations and citations == set(evidence), "unmatched citations")
        sections = re.split(r"\[([1-9][0-9]*)\]", context)
        passages = dict(zip(sections[1::2], sections[2::2]))
        require(len(passages) == len(sections[1::2]), "ambiguous evidence labels")
        for label, quote in evidence.items():
            require(isinstance(quote, str) and quote.strip() and quote in passages.get(label, ""),
                    "citation passage mismatch")


class GroupSplitMixin:
    """Place before v5.FamilyShardWriter in the adapter's bases to keep each work in one split."""

    @staticmethod
    def _is_val(doc_id: str) -> bool:
        group, separator, item = doc_id.partition(":")
        require(digest(group) and separator and digest(item), "expected grouped document ID")
        return int(group[:16], 16) % 100 == 0


def writer_input(row: dict) -> tuple[str, dict]:
    """Convert a reviewed record to the writer input. Keep the original row as private evidence."""
    validate_record(row)
    f = BY_NAME[row["family"]]
    group = hashlib.sha256(row["group_id"].encode()).hexdigest()
    item = hashlib.sha256((row["source_id"] + "\0" + row["doc_id"]).encode()).hexdigest()
    doc_id = f"{group}:{item}"
    split = "val" if GroupSplitMixin._is_val(doc_id) else "train"
    if f.masked:
        return split, {"segments": [
            {"text": row["context"], "supervised": False},
            {"text": row["text"], "supervised": True},
        ]}
    return split, {"doc_id": doc_id, "source_id": row["source_id"], "url": row["url"],
                   "licence": row["license"], "family": family_config(f)["writer_family"],
                   "text": row["text"], "path": row.get("path"), "pii_redactions": row["pii_redactions"]}


def confined(path: Path) -> Path:
    """Restrict all local reads/writes to this lane, rejecting redirected path components."""
    path = path if path.is_absolute() else LANE / path
    require(path.is_relative_to(LANE) and ".." not in path.parts, "path outside lane")
    current = LANE
    for part in path.relative_to(LANE).parts:
        current /= part
        require(":" not in part and not current.is_symlink(), "redirected path")
        if current.exists():
            attrs = getattr(current.lstat(), "st_file_attributes", 0)
            require(not attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT, "redirected path")
    require(path.resolve().is_relative_to(LANE), "resolved path outside lane")
    return path


def regular_file(path: Path) -> Path:
    path = confined(path)
    require(path.is_file() and path.stat().st_nlink == 1, "missing, linked or non-regular file")
    return path


def read_json_bytes(path: Path) -> bytes:
    require(path.suffix == ".json", "expected JSON metadata")
    with regular_file(path).open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    require(len(raw) <= 8 * 1024 * 1024, "metadata too large")
    return raw


def check_records(path: Path) -> int:
    require(path.suffix == ".jsonl", "expected JSONL")
    limit = 4 * 1024 * 1024
    count = 0
    with regular_file(path).open("rb") as stream:
        while line := stream.readline(limit + 1):
            count += 1
            try:
                require(len(line) <= limit, "record too large")
                writer_input(parse_json(line))
            except (ValueError, RecursionError, TypeError, OverflowError):
                raise RecipeError(f"record {count} failed admission") from None
    require(count > 0, "empty record set")
    return count


def check_binary(folder: Path, entry: dict, seen: set, size: int, *, mask: bool) -> None:
    """Stream only declared flat shard files. Never use mmap or deserialize model files."""
    name = entry.get("filename")
    require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*\.bin", name)
            and ".." not in name and name.casefold() not in seen, "unsafe or duplicate shard")
    seen.add(name.casefold())
    path = regular_file(folder / name)
    require(path.stat().st_size == size == entry.get("num_bytes") and digest(entry.get("sha256")),
            "bad shard size or digest")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        first = stream.read(1 if mask else 2)
        require(first == (b"\x00" if mask else b"\x0f\x00"), "wrong first mask or file_sep")
        sha.update(first)
        supervised = False
        while block := stream.read(1024 * 1024):
            if mask:
                require(not block.translate(None, b"\x00\x01"), "invalid mask byte")
                supervised |= b"\x01" in block
            sha.update(block)
        require(not mask or supervised, "empty supervision")
    require(sha.hexdigest() == entry["sha256"], "shard hash mismatch")


def check_ranges(m: dict, shards: list) -> None:
    ranges = m["doc_ranges"]
    bounds = [ranges["tokenizer_skip"], ranges["val"], ranges["train"]] + [s["doc_range"] for s in shards]
    for pair in bounds:
        require(isinstance(pair, list) and len(pair) == 2 and all(type(v) is int and v >= 0 for v in pair),
                "invalid document bounds")
    skip, val, train = bounds[:3]
    require(skip[0] == 0 and skip[1] <= val[0] < val[1] <= train[0] < train[1], "overlapping splits")
    cursor = train[0]
    for start, end in bounds[3:]:
        require(cursor == start < end, "non-contiguous train ranges")
        cursor = end
    require(cursor == train[1], "incomplete train ranges")


def check_pack(folder: Path) -> None:
    """Check a portable, pre-deployment pack and its proof. Never rewrite manifests or shard bytes."""
    folder = confined(folder)
    f = BY_NAME.get(folder.name)
    require(f is not None, "unknown pack directory")
    raw = read_json_bytes(folder / "manifest.json")
    m = parse_json(raw)
    proof = parse_json(read_json_bytes(folder / "DECONTAMINATION-PROOF.json"))
    scan_for_leaks(proof)
    require(isinstance(m, dict) and isinstance(proof, dict), "expected manifest and proof objects")
    # This is the sole relative traversal used by the cloud stager, for the tokenizer.
    require(m.get("tokenizer_dir") == "../../tok32k_ml_v2", "wrong portable tokenizer location")
    scan_for_leaks({k: v for k, v in m.items() if k != "tokenizer_dir"})
    require(m.get("complete") is True and m.get("dtype") == "uint16" and m.get("format_version") == 2
            and m.get("file_sep_token_id") == 15 and m.get("eos_token_id") == 2
            and m.get("tokenizer_json_sha256") == TOKENIZER_SHA256, "incompatible or incomplete pack")
    allowed = {lic for key in f.sources for lic in SOURCES[key]["license_allowlist"]}
    for field in ("license", "licence", "license_id", "licence_id"):
        if field in m:
            require(m[field] in allowed, "unexpected pack license")
    if "licence_counts" in m:
        require(isinstance(m["licence_counts"], dict) and set(m["licence_counts"]) <= allowed,
                "unexpected license counts")
    v5 = m.get("schema") == "orrery-v5-family-shards-v1"
    if v5:
        require(not f.masked and m.get("family") == family_config(f)["writer_family"]
                and m.get("document_format", "").startswith("<|file_sep|>"), "wrong v5 document family")
        sources = m.get("sources")
        require(isinstance(sources, list) and sources, "missing v5 provenance")
        for src in sources:
            key = src["name"]
            require(key in f.sources and src["dataset_id"] == SOURCES[key]["dataset_id"]
                    and src["revision"] == SOURCES[key]["revision"], "unexpected v5 source")
        require(bool(m.get("licence_counts")), "missing v5 license counts")
    else:
        require(m.get("format") == ("orrery-midtrain-structured-v1" if f.masked else "orrery-file-sep-v1"),
                "wrong document format")
    require(proof.get("data_manifest_sha256") == hashlib.sha256(raw).hexdigest(), "proof digest mismatch")
    expected = [f"evalsets/{suite}/problems.jsonl" for suite in EVAL_SUITES]
    checked = proof.get("eval_sources_checked")
    require(type(proof.get("blocked_hits")) is int and proof["blocked_hits"] == 0
            and proof.get("eval_sources_checked_count") == len(expected)
            and isinstance(checked, list) and sorted(checked) == sorted(expected), "incomplete or failed decontamination")
    shards = m["shards"]["train_shards"]
    require(isinstance(shards, list) and shards, "no training shards")
    check_ranges(m, shards)
    require(set(m.get("sidecars", {})) == ({"lossmask"} if f.masked else set()), "wrong sidecars")
    side = m["sidecars"]["lossmask"] if f.masked else {}
    if f.masked:
        require(len(side["train_shards"]) == len(shards), "misaligned masks")
    seen = set()
    for split, records in (("train", shards), ("val", [m["shards"]["val"]])):
        total = 0
        for index, entry in enumerate(records):
            count = entry["num_tokens"]
            require(type(count) is int and count >= 3, "invalid shard token count")
            check_binary(folder, entry, seen, 2 * count, mask=False)
            if v5:
                meta = entry["doc_meta"]
                name = meta["filename"]
                require(re.fullmatch(r"[\w.-]+\.doc_meta\.parquet", name) and ".." not in name and name.casefold() not in seen
                        and meta["rows"] == entry["raw_docs"] > 0, "invalid document metadata")
                seen.add(name.casefold())
                with regular_file(folder / name).open("rb") as stream:
                    require(hashlib.file_digest(stream, "sha256").hexdigest() == meta["sha256"],
                            "document metadata hash mismatch")
            if f.masked:
                mask = side["train_shards"][index] if split == "train" else side["val"]
                check_binary(folder, mask, seen, count, mask=True)
            total += count
        require(m["token_counts"][split] == total, "token count mismatch")
    seen.update({"manifest.json", "decontamination-proof.json"})
    actual = [p.name.casefold() for p in folder.iterdir()]
    require(len(actual) == len(seen) and set(actual) == seen, "undeclared file in pack directory")


def compile_configs(node1: str, bucket: str) -> dict[str, bytes]:
    check_roots(node1, bucket)
    configs = {}
    for expert in TITLES:
        builder = builder_config(expert)
        require(all(re.fullmatch("[0-9a-f]{40}", s["revision"]) for s in builder["sources"].values()),
                "unpinned source")
        raw = (json.dumps(builder, indent=2, allow_nan=False) + "\n").encode()
        scan_for_leaks(parse_json(raw))
        configs[f"builders/{expert}_builder.json"] = raw
        for target, root in (("node1", node1), ("bucket", bucket)):
            raw = render_mix(expert, target, root)
            validate_mix(raw, expert, target, root)
            configs[f"{target}/{expert}_families_{target}.json"] = raw
    return configs


def write_configs(out_dir: Path, node1: str = NODE1_DATA, bucket: str = BUCKET_ROOT,
                  *, check: bool = False) -> int:
    """Preflight all files before replacing any. Refuse extra files in uploadable directories."""
    out = confined(out_dir)
    require(out != LANE, "select a dedicated output subdirectory")
    configs = compile_configs(node1, bucket)
    for relative in configs:
        path = confined(out / relative)
        if path.exists():
            regular_file(path)
    for subdir in {Path(name).parent for name in configs}:
        if (out / subdir).exists():
            require(all(p.relative_to(out).as_posix() in configs for p in (out / subdir).iterdir()),
                    "unexpected file in generated config directory")
    if not check:
        out.mkdir(parents=True, exist_ok=True)
        # Inherit the lane ACL on Windows. A mode-0700 temp directory can lock
        # out the restricted process that created it. Never stage inside bucket/.
        staged = {}
        try:
            for relative, data in configs.items():
                path = out / f".{uuid4().hex}.json"
                with path.open("xb") as stream:
                    staged[relative] = path
                    stream.write(data)
                require(read_json_bytes(path) == data, "staged byte mismatch")
            for relative, path in staged.items():
                dest = out / relative
                dest.parent.mkdir(exist_ok=True)
                path.replace(dest)
        finally:
            for path in staged.values():
                path.unlink(missing_ok=True)
    for relative, data in configs.items():
        raw = read_json_bytes(out / relative)
        target, filename = relative.split("/")
        if target == "builders":
            scan_for_leaks(parse_json(raw))
        else:
            validate_mix(raw, filename.split("_")[0], target, node1 if target == "node1" else bucket)
        require(raw == data, "generated config differs from canonical recipe")
    return len(configs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="lane-relative config directory")
    parser.add_argument("--node1-root", default=NODE1_DATA, help="Node1 data directory")
    parser.add_argument("--bucket-root", default=BUCKET_ROOT, help="mounted bucket prefix before /data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the generated set without writing")
    mode.add_argument("--check-records", type=Path, metavar="JSONL", help="validate reviewed, normalized documents")
    mode.add_argument("--check-pack", type=Path, metavar="DIR", help="verify one portable pack and proof")
    mode.add_argument("--scan", type=Path, metavar="JSON", help="scan portable JSON keys and values for leaks")
    args = parser.parse_args(argv)
    try:
        if args.check_records is not None:
            print(f"Validated {check_records(args.check_records)} reviewed records.")
        elif args.check_pack is not None:
            check_pack(args.check_pack)
            print("Verified one portable pack, shard hashes and decontamination proof.")
        elif args.scan is not None:
            scan_for_leaks(parse_json(read_json_bytes(args.scan)))
            print("Portable JSON leak scan passed.")
        else:
            count = write_configs(args.out_dir, args.node1_root, args.bucket_root, check=args.check)
            print(f"Verified {count} configs for E12-E15. All eight family mixes total 1.000000.")
        return 0
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError) as exc:
        # Only controlled validation reasons can be reflected. Never log untrusted values or paths.
        message = str(exc) if isinstance(exc, RecipeError) else type(exc).__name__
        print(f"Validation failed: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
