"""CPU-only, offline recipe generation and text admission checks for E16--E23.

This module never imports the trainer, fetches sources, opens model weights, or
executes corpus code. Generated recipes are executable *contracts* for a corpus
builder: null source revisions deliberately block admission until an operator
pins the reviewed source snapshot. Ownership is caller-local; functions retain
no caller-owned mutable values and have no thread affinity.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
from fractions import Fraction
import fnmatch
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any, Iterable
import unicodedata

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

LANE_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIGS_DIR = LANE_ROOT / "configs" / "wave3_e16_e23"
NODE1_ROOT = "/srv/orrery/moe-32x1-v1"
BUCKET_ROOT = "/bucket/moe-32x1-v1"
MAX_TEXT_BYTES = 1_048_576
MAX_CONFIG_BYTES = 4_194_304
MAX_REFERENCE_BYTES = 8_388_608
MAX_EVAL_NGRAMS = 250_000
MAX_FINDINGS = 1000
SHA_RE = re.compile(r"[0-9a-f]{40}\Z")
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,95}\Z")
TEXT_EXTENSIONS = [".md", ".rst", ".txt", ".adoc", ".py", ".c", ".cc", ".cpp", ".h", ".hpp", ".rs", ".go", ".sh", ".yaml", ".yml", ".json", ".toml", ".tf", ".hcl", ".hlsl", ".glsl", ".wgsl", ".vert", ".frag", ".comp", ".cu", ".cuh", ".hip", ".cmake", ".cs", ".usf", ".ush", ".java", ".kt", ".kts", ".scala", ".sbt", ".groovy", ".gradle", ".xml", ".properties", ".proto", ".csproj", ".props", ".targets", ".sln", ".ps1", ".psm1", ".psd1", ".idl", ".rc", ".sql", ".v", ".sv", ".vh", ".svh", ".vhd", ".vhdl", ".s", ".asm", ".ld", ".dts", ".dtsi", ".conf", ".cfg", ".ini", ".ipynb"]
FORBIDDEN_EXTENSIONS = {".pt", ".pth", ".safetensors", ".gguf", ".bin", ".onnx", ".ckpt", ".pkl", ".pickle", ".npy", ".npz", ".dll", ".so", ".exe", ".zip", ".gz", ".tar", ".png", ".jpg", ".pdf"}
EXCLUDED_COMPONENTS = {".git", "vendor", "vendored", "third_party", "thirdparty", "third-party", "external", "extern", "dependencies", "generated", "build", "dist", "assets", "models", "weights", "checkpoints", "datasets", "node_modules"}
EXCLUDE_GLOBS = ["**/vendor/**", "**/third_party/**", "**/thirdparty/**", "**/external/**", "**/generated/**", "**/assets/**", "**/weights/**", "**/checkpoints/**", "**/datasets/**", "**/testdata/**", "**/fixtures/**", "**/benchmarks/**", "**/HumanEval/**", "**/MBPP/**", "**/cryptanalysis/**", "**/attacks/**", "**/exploits/**"]
PERMISSIVE_LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0", "CC-BY-4.0"}
LEAK_PATTERNS = (
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----", re.I)),
    ("credential", re.compile(r"\b(?:password|passwd|api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret[_-]?key)[\"']?\s*[=:]\s*[\"']?[^\s\"',;}{]{8,}", re.I)),
    ("access_token", re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{20,})\b")),
    ("private_path", re.compile(r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\\\s]+\\|/(?:home|Users|root)/|file://)", re.I)),
    # All email components are bounded: failed matches cannot rescan an
    # arbitrarily long dotted string as an unbounded local part/domain.
    ("email", re.compile(r"\b[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?){0,7}\.[A-Za-z]{2,63}\b")),
    ("private_address", re.compile(r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b")),
    ("private_hostname", re.compile(r"\b(?:[A-Za-z][A-Za-z0-9-]{0,62}\.){1,8}(?:internal|local|lan)\b", re.I)),
    ("url_credentials", re.compile(r"https?://[^/\s:@]+:[^/\s@]+@", re.I)),
)


def _source(repo: str, license_id: str | list[str], paths: list[str], *, branch: str = "main", license_file: str = "LICENSE", exclude_globs: list[str] | None = None) -> dict[str, Any]:
    return {"id": repo, "url": "https://github.com/" + repo,
            "revision": None, "admission_status": "blocked_until_revision_pinned",
            "license": list(license_id) if isinstance(license_id, list) else license_id,
            "license_url": f"https://github.com/{repo}/blob/{branch}/{license_file}",
            "license_evidence_status": "project_license_observed_file_license_review_required",
            "license_sha256": None, "include_globs": paths,
            "exclude_globs": list(EXCLUDE_GLOBS) + list(exclude_globs or []), "file_license_required": True,
            "attribution_required": True, "preserve_license_and_notice": True}


def specifications() -> dict[str, dict[str, Any]]:
    """Return independently owned source candidates and intended token shares.

    Project license evidence identifies candidates only. Snapshot pins, selected
    file licenses, source notices and benchmark removal remain admission gates.
    Shares are planning allocations, not measured available corpus volume.
    """
    return {
        "e16": {
            "specialty": "JVM & Enterprise Backend",
            "topics": ["Java", "Kotlin", "Scala", "distributed services", "enterprise backend"],
            "shares": [45, 35, 20],
            "sources": [
                _source("spring-projects/spring-framework", "Apache-2.0", ["spring-core/src/main/**", "spring-context/src/main/**", "spring-web/src/main/**", "framework-docs/**"], license_file="LICENSE.txt"),
                _source("ktorio/ktor", "Apache-2.0", ["ktor-server/**", "ktor-client/**", "ktor-http/**"]),
                _source("apache/pekko", "Apache-2.0", ["actor/src/main/**", "remote/src/main/**", "cluster/src/main/**", "docs/src/main/**"])],
            "coverage_limits": ["Candidate application/framework code is selected; proprietary enterprise applications and JVM runtime binaries are excluded."]},
        "e17": {
            "specialty": "Go & High-Concurrency Networking",
            "topics": ["Go", "gRPC", "HTTP/3", "proxies", "load balancers", "concurrency"],
            "shares": [40, 30, 30],
            "sources": [
                _source("golang/go", "BSD-3-Clause", ["src/net/**", "src/context/**", "src/sync/**", "src/runtime/**"], branch="master"),
                _source("grpc/grpc", "Apache-2.0", ["doc/**", "src/core/**", "examples/**"], branch="master"),
                _source("caddyserver/caddy", "Apache-2.0", ["modules/caddyhttp/**", "caddy.go", "listeners.go"], branch="master")],
            "coverage_limits": ["The gRPC family includes language-neutral protocol/runtime material; Go networking is anchored by the Go and Caddy families."]},
        "e18": {
            "specialty": ".NET, C# & Windows Internals",
            "topics": ["C#", "Win32/COM interop", "PowerShell", "MSVC", "MSBuild", "Windows runtime engineering"],
            "shares": [50, 25, 25],
            "sources": [
                _source("dotnet/runtime", "MIT", ["src/libraries/**", "src/coreclr/**", "docs/**"], license_file="LICENSE.TXT"),
                _source("PowerShell/PowerShell", "MIT", ["src/**", "docs/**"], branch="master", license_file="LICENSE.txt"),
                _source("dotnet/msbuild", "MIT", ["src/**"], exclude_globs=["**/*.UnitTests/**", "**/*.Tests/**", "**/tests/**", "**/test/**", "**/samples/**"])],
            "coverage_limits": ["Win32/COM coverage comes from permissive runtime interop implementations; Windows SDK headers, proprietary Windows source and MSVC compiler implementation are excluded.", "MSBuild implementation and project/build integration text are included as candidates; the MSVC compiler implementation remains excluded."]},
        "e19": {
            "specialty": "Embedded, Firmware & Hardware",
            "topics": ["ARM", "RISC-V", "Verilog/SystemVerilog", "VHDL", "RTOS", "bare-metal drivers"],
            "shares": [40, 30, 30],
            "sources": [
                _source("zephyrproject-rtos/zephyr", "Apache-2.0", ["kernel/**", "drivers/**", "arch/arm/**", "arch/riscv/**", "doc/**"]),
                _source("FreeRTOS/FreeRTOS-Kernel", "MIT", ["tasks.c", "queue.c", "list.c", "timers.c", "event_groups.c", "stream_buffer.c", "include/**", "portable/**"], license_file="LICENSE.md"),
                _source("lowRISC/opentitan", "Apache-2.0", ["hw/ip/**", "sw/device/**", "doc/**"], branch="master")],
            "coverage_limits": ["FreeRTOS uses the kernel repository directly so its source revision attests the selected content.", "The HDL candidate family emphasizes SystemVerilog; no distinct VHDL corpus is claimed."]},
        "e20": {
            "specialty": "Databases & Storage Engines",
            "topics": ["query plans", "indexing", "storage engines", "Kafka", "Spark", "Postgres/SQLite internals"],
            "shares": [35, 25, 20, 20],
            "sources": [
                _source("duckdb/duckdb", "MIT", ["src/**", "tools/**"]),
                _source("apache/kafka", "Apache-2.0", ["clients/src/main/**", "core/src/main/**", "storage/src/main/**", "docs/**"], branch="trunk"),
                _source("apache/datafusion", "Apache-2.0", ["datafusion/**", "docs/source/**"], license_file="LICENSE.txt"),
                _source("apache/spark", "Apache-2.0", ["sql/core/src/main/**", "sql/catalyst/src/main/**", "streaming/src/main/**"], branch="master")],
            "coverage_limits": ["Current candidates cover SQL planning, indexing and streaming/storage implementations; PostgreSQL/SQLite-specific source is not included under this SPDX allowlist; Spark bundled third-party components require exclusion and per-file review."]},
        "e21": {
            "specialty": "Testing, QA & Debugging",
            "topics": ["unit tests", "property testing", "fuzz tests", "crash triage", "sanitizers", "profiling"],
            "shares": [30, 25, 25, 20],
            "sources": [
                _source("pytest-dev/pytest", "MIT", ["src/**", "doc/en/**"]),
                _source("google/googletest", "BSD-3-Clause", ["googletest/include/**", "googletest/src/**", "googlemock/include/**", "googlemock/src/**", "docs/**"]),
                _source("google/oss-fuzz", "Apache-2.0", ["docs/**", "infra/**"], branch="master"),
                _source("leanovate/gopter", "MIT", ["*.go", "gen/**", "prop/**"], branch="master", exclude_globs=["*_test.go", "**/*_test.go"])],
            "coverage_limits": ["OSS-Fuzz supplies defensive fuzzing/sanitizer workflows; vulnerability payloads and exploit directories are excluded.", "Gopter supplies a dedicated property-testing implementation; profiler implementations remain outside the initial source selection."]},
        "e22": {
            "specialty": "Architecture & Technical Design",
            "topics": ["RFCs", "API design", "trade-off analysis", "runbooks", "distributed system design"],
            "shares": [40, 30, 30],
            "prose_source_ids": ["kubernetes/enhancements", "open-telemetry/opentelemetry-specification"],
            "sources": [
                _source("kubernetes/enhancements", "Apache-2.0", ["keps/**"], branch="master"),
                _source("open-telemetry/opentelemetry-specification", "Apache-2.0", ["specification/**"]),
                _source("googleapis/googleapis", "Apache-2.0", ["google/api/**", "google/longrunning/**"], branch="master")],
            "coverage_limits": ["RFC/specification and API design text dominates this recipe; operational runbooks require separate file-level review and no private production runbooks are included."]},
        "e23": {
            "specialty": "Business, Finance & Licensing",
            "topics": ["economics", "accounting", "software licensing/compliance", "business strategy", "financial systems"],
            "shares": [30, 20, 25, 25],
            "prose_source_ids": [],
            "sources": [
                _source("apache/fineract", "Apache-2.0", ["fineract-provider/src/main/**", "docs/**"], branch="develop", license_file="LICENSE_SOURCE"),
                _source("ledger/ledger", "BSD-3-Clause", ["src/**", "doc/**"], license_file="LICENSE.md"),
                _source("oss-review-toolkit/ort", "Apache-2.0", ["docs/**", "model/src/main/**", "evaluator/src/main/**", "reporter/src/main/**"]),
                _source("QuantEcon/QuantEcon.py", "MIT", ["quantecon/**", "docs/**"], exclude_globs=["**/tests/**", "**/test/**"])],
            "coverage_limits": ["Financial/accounting software, computational economics and license-compliance engineering are candidates after per-file review; no standalone economics textbook, investment advice or business-strategy corpus is claimed.", "Do not ingest customer financial records, account identifiers or proprietary license agreements."]},
    }


def apportion_weights(shares: Iterable[int | str | Decimal]) -> list[Decimal]:
    """Largest-remainder apportionment in integer millionths; stable input ties."""
    try:
        values = [Decimal(str(x)) for x in shares]
    except ArithmeticError as error:
        raise ValueError("shares must be positive finite numbers") from error
    if not values or any(not x.is_finite() or x <= 0 or abs(x.as_tuple().exponent) > 1000 or len(x.as_tuple().digits) > 1000 for x in values):
        raise ValueError("shares must be positive finite numbers")
    # Fractions keep extreme decimal inputs exact independently of Decimal's
    # ambient precision; the final public numbers are integer millionths.
    fractions = [Fraction(value) for value in values]
    total = sum(fractions)
    exact = [value * 1_000_000 / total for value in fractions]
    units = [value.numerator // value.denominator for value in exact]
    remainder = 1_000_000 - sum(units)
    for i in sorted(range(len(values)), key=lambda j: (-(exact[j] - units[j]), j))[:remainder]:
        units[i] += 1
    if any(value <= 0 for value in units):
        raise ValueError("share too small for six decimal representation")
    return [Decimal(f"{value // 1_000_000}.{value % 1_000_000:06d}") for value in units]


def _dumps(value: Any, level: int = 0) -> str:
    """Serialize finite Decimal values as numeric six-place JSON lexemes."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("non-finite JSON number")
        return format(value, ".6f")
    if isinstance(value, dict):
        return "{\n" + ",\n".join("  " * (level + 1) + json.dumps(k) + ": " + _dumps(v, level + 1) for k, v in value.items()) + "\n" + "  " * level + "}"
    if isinstance(value, list):
        return "[\n" + ",\n".join("  " * (level + 1) + _dumps(v, level + 1) for v in value) + "\n" + "  " * level + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _loads(text: str) -> Any:
    def reject_constant(_: str) -> None:
        raise ValueError("non-finite JSON number")
    try:
        return json.loads(text, parse_float=Decimal, object_pairs_hook=_reject_duplicates, parse_constant=reject_constant)
    except (RecursionError, OverflowError) as error:
        raise ValueError("JSON nesting or number exceeds supported bounds") from error


def _no_symlink(path: Path) -> bool:
    # Reject Windows junctions as well as symlinks; both redirect path ownership.
    return not any(p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction())
                   for p in (path, *path.parents))


def _read_text(path: Path, max_bytes: int) -> str:
    if ".." in path.parts or path.suffix.lower() in FORBIDDEN_EXTENSIONS or not _no_symlink(path):
        raise ValueError("forbidden binary or symlink input")
    if not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError("missing or oversized input")
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes or b"\x00" in data:
        raise ValueError("binary or oversized input")
    return data.decode("utf-8", errors="strict")


def _root(value: str, *, bucket: bool = False) -> str:
    if not isinstance(value, str) or not value.startswith("/") or "\\" in value or ":" in value:
        raise ValueError("root must be an absolute POSIX path")
    if value.endswith("/"):
        value = value.rstrip("/")
    parts = value.split("/")[1:]
    if not parts or any(not re.fullmatch(r"[A-Za-z0-9_-]+", p) for p in parts):
        raise ValueError("root contains unsafe path component")
    if bucket and (not value.startswith("/bucket/") or len(parts) != 2):
        raise ValueError("bucket root must be /bucket/<bucket-name>")
    if _text_leaks(value):
        raise ValueError("root contains private host information")
    return value


def _text_leaks(text: str) -> list[tuple[str, int]]:
    findings = []
    for kind, pattern in LEAK_PATTERNS:
        for match in pattern.finditer(text):
            findings.append((kind, text.count("\n", 0, match.start()) + 1))
            if len(findings) >= MAX_FINDINGS:
                return findings
    return findings


def _json_leak_types(value: Any) -> set[str]:
    """Inspect decoded JSON values and credential keys without emitting values."""
    kinds: set[str] = set()
    pending = [value]
    credential_keys = {"password", "passwd", "apikey", "accesstoken", "authtoken", "clientsecret", "secretkey", "secret", "token", "authorization"}
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            for key, child in item.items():
                kinds.update(kind for kind, _ in _text_leaks(str(key)))
                normalized = re.sub(r"[^a-z]", "", str(key).casefold())
                if normalized in credential_keys and ((isinstance(child, str) and len(child.strip()) >= 8) or (isinstance(child, (int, Decimal)) and not isinstance(child, bool) and len(str(child)) >= 8)):
                    kinds.add("credential")
                pending.append(child)
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str):
            kinds.update(kind for kind, _ in _text_leaks(item))
    return kinds


def _finding(kind: str, path: Path, root: Path, line: int = 0) -> dict[str, Any]:
    # Filenames themselves can contain an email, token or private host path.
    # An opaque stable identifier preserves correlation without disclosing them.
    label = "input-" + hashlib.sha256(str(path.absolute()).encode("utf-8")).hexdigest()[:16]
    return {"type": kind, "path": label, "line": line}


def scan_for_leaks(paths: Iterable[Path], root: Path) -> list[dict[str, Any]]:
    """Scan bounded UTF-8 files; report locations/types without secret excerpts."""
    result = []
    for candidate in paths:
        path = Path(candidate)
        try:
            if ".." in path.parts or not path.resolve().is_relative_to(Path(root).resolve()):
                raise ValueError("outside scan root")
            text = _read_text(path, MAX_CONFIG_BYTES)
        except (OSError, ValueError, UnicodeError):
            result.append(_finding("unreadable_or_unsafe_input", path, Path(root)))
            if len(result) >= MAX_FINDINGS:
                return result[:MAX_FINDINGS]
            continue
        # Parse JSON before scanning to expose escaped host paths/token strings.
        try:
            parsed = _loads(text)
        except ValueError:
            parsed = None
            if path.suffix.lower() == ".json":
                result.append(_finding("invalid_json", path, Path(root)))
        for kind, line in _text_leaks(text):
            result.append(_finding(kind, path, Path(root), line))
        if parsed is not None:
            existing = {x["type"] for x in result if x["path"] == _finding("", path, Path(root))["path"]}
            for kind in sorted(_json_leak_types(parsed)):
                if kind not in existing:
                    result.append(_finding(kind, path, Path(root), 1))
                    existing.add(kind)
        if len(result) >= MAX_FINDINGS:
            return result[:MAX_FINDINGS]
    return result


def validate_mix_file(path: Path) -> None:
    """Validate loader row fields, literal six-place weights, exact sum and paths."""
    text = _read_text(Path(path), MAX_CONFIG_BYTES)
    rows = _loads(text)
    if not isinstance(rows, list) or not rows:
        raise ValueError("mix must be a nonempty JSON array")
    # Decimal normalizes exponent spelling, so retain a second parse's original
    # floating-point token strings to distinguish 0.300000 from 300000e-6.
    # The first parse above already rejects duplicate fields and non-finite data.
    literal_rows = json.loads(text, parse_float=str)
    seen_names: set[str] = set()
    seen_paths: set[str] = set()
    total = Fraction(0)
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {"name", "manifest", "weight", "fim_rate", "loss_mask_sidecar"}:
            raise ValueError("mix row missing loader fields")
        name, manifest, weight = row["name"], row["manifest"], row["weight"]
        if not isinstance(name, str) or not NAME_RE.fullmatch(name) or name in seen_names:
            raise ValueError("invalid or duplicate family")
        if not isinstance(manifest, str) or manifest in seen_paths or not manifest.endswith(f"/data/{name}/manifest.json"):
            raise ValueError("invalid or duplicate manifest")
        prefix = manifest[:-len(f"/data/{name}/manifest.json")]
        _root(prefix, bucket=prefix.startswith("/bucket/"))
        if not isinstance(weight, Decimal) or not weight.is_finite() or weight.as_tuple().exponent != -6 or not 0 < weight <= 1:
            raise ValueError("weights must be numeric positive six-decimal literals")
        literal_weight = literal_rows[index].get("weight")
        if not isinstance(literal_weight, str) or not re.fullmatch(r"[0-9]+\.[0-9]{6}", literal_weight):
            raise ValueError("weight token must use fixed six-decimal notation")
        if isinstance(row["fim_rate"], bool) or not isinstance(row["fim_rate"], (int, Decimal)) or not 0 <= row["fim_rate"] <= 1:
            raise ValueError("invalid FIM rate")
        if row["loss_mask_sidecar"] not in ("", "lossmask"):
            raise ValueError("invalid loss mask sidecar")
        seen_names.add(name)
        seen_paths.add(manifest)
        total += Fraction(weight)
    if total != Fraction(1):
        raise ValueError("mix weights must sum exactly to 1.000000")
    if scan_for_leaks([Path(path)], Path(path).parent):
        raise ValueError("mix leak scan failed")


def _recipe(expert: str, spec: dict[str, Any], profile: str, root: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    weights = apportion_weights(spec["shares"])
    families, mixes = [], []
    for source, weight in zip(spec["sources"], weights):
        name = expert + "_" + re.sub(r"[^a-z0-9]+", "_", source["id"].lower()) + "_clean"
        fim = Decimal("0.000000") if source["id"] in spec.get("prose_source_ids", []) else Decimal("0.150000")
        families.append({"name": name, "source_ids": [source["id"]], "weight": weight,
                         "train_token_target": int(Fraction(weight) * 1_000_000_000),
                         "manifest": f"{root}/data/{name}/manifest.json"})
        mixes.append({"name": name, "manifest": families[-1]["manifest"], "weight": weight,
                      "fim_rate": fim, "loss_mask_sidecar": ""})
    recipe = {"schema_version": 1, "expert": expert.upper(), "specialty": spec["specialty"],
              "profile": profile, "storage_root": root,
              "status": "recipe_ready_corpus_admission_blocked_until_pinned",
              "topics": spec["topics"], "coverage_limits": spec.get("coverage_limits", []),
              "sources": spec["sources"], "families": families,
              "builder": {"implementation_contract": "offline_text_jsonl_v1", "cpu_only": True,
                          "environment": {"CUDA_VISIBLE_DEVICES": "-1"},
                          "fetch_sources": False, "execute_source_code": False,
                          "allowed_text_extensions": list(TEXT_EXTENSIONS), "max_document_bytes": MAX_TEXT_BYTES,
                          "encoding": "utf-8-strict", "exclude_components": sorted(EXCLUDED_COMPONENTS),
                          "reject_unknown_file_license": True, "preserve_license_and_notice": True,
                          "provenance_fields": ["text", "source_id", "source_path", "source_revision", "license", "attribution", "file_license_evidence"],
                          "file_license_evidence_schema": {"license": "same SPDX license as row", "license_sha256": "same 64-hex SHA256 as pinned source license", "reviewed": True},
                          "document_framing": "file_sep + source_path + newline + text + eos",
                          "dedup": {"exact": "sha256_normalized_text", "near_duplicate": "required_external_minhash_before_tokenization", "cross_expert_global_index": True},
                          "split": {"unit": "source_revision_repository", "train_fraction": "0.990000", "validation_fraction": "0.010000", "seed": 3811},
                          "decontamination": {"required_eval_reference": True, "normalized_word_ngram": 13, "drop_entire_document": True},
                          "tokenizer": {"relative_dir": "../../tok32k_ml_v2", "require_sha256_match": True},
                          "manifest_gates": ["complete=true", "nonempty train_shards", "positive train token count", "tokenizer SHA256 match", "document start token check", "license/provenance check", "eval decontamination", "leak scan"],
                          "permitted_licenses": sorted(PERMISSIVE_LICENSES),
                          "security_scope": "defensive auditing, secure implementation, established cryptographic API use and remediation",
                          "excluded_security_content": ["cryptanalysis", "cryptographic protection bypass", "exploit payloads", "credential dumps"],
                          "publication": "private_staging_only_separate_publication_review_required"}}
    return recipe, mixes


def _validate_recipe(recipe: Any, *, admission: bool = False) -> dict[str, Any]:
    """Validate the complete versioned recipe contract, allowing snapshot pins.

    Roots, immutable source revisions and license digests are operator inputs.
    Changing source selection, policy gates or field semantics requires an
    intentional generator/schema change, rather than silently weakening a file.
    """
    if not isinstance(recipe, dict):
        raise ValueError("recipe must be an object")
    expert = recipe.get("expert")
    profile = recipe.get("profile")
    if not isinstance(expert, str) or expert not in {f"E{i}" for i in range(16, 24)} or not isinstance(profile, str) or profile not in {"node1", "bucket"}:
        raise ValueError("invalid expert or profile")
    root = _root(recipe.get("storage_root"), bucket=profile == "bucket")
    expected, _ = _recipe(expert.lower(), specifications()[expert.lower()], profile, root)
    sources = recipe.get("sources")
    if not isinstance(sources, list) or len(sources) != len(expected["sources"]):
        raise ValueError("invalid source selection")
    normalized_sources = []
    for source, contract in zip(sources, expected["sources"]):
        if not isinstance(source, dict):
            raise ValueError("source must be an object")
        revision, digest = source.get("revision"), source.get("license_sha256")
        if revision is not None and (not isinstance(revision, str) or not SHA_RE.fullmatch(revision)):
            raise ValueError("invalid source revision")
        if digest is not None and (not isinstance(digest, str) or not SHA256_RE.fullmatch(digest)):
            raise ValueError("invalid source license hash")
        if admission and (revision is None or digest is None):
            raise ValueError("source revision and license hash must be pinned")
        normalized = dict(source)
        normalized["revision"] = None
        normalized["license_sha256"] = None
        if not _same_contract(normalized, contract):
            raise ValueError("source policy differs from reviewed contract")
        normalized_sources.append(normalized)
    normalized_recipe = dict(recipe)
    normalized_recipe["sources"] = normalized_sources
    if not _same_contract(normalized_recipe, expected):
        raise ValueError("recipe differs from reviewed contract")
    for family in recipe["families"]:
        weight = family["weight"]
        if not isinstance(weight, Decimal) or not weight.is_finite() or weight.as_tuple().exponent != -6 or not 0 < weight <= 1:
            raise ValueError("family weight must be a six-decimal number")
    if sum((Fraction(f["weight"]) for f in recipe["families"]), Fraction(0)) != Fraction(1):
        raise ValueError("recipe family weights must sum to 1.000000")
    if _json_leak_types(recipe):
        raise ValueError("recipe leak scan failed")
    return recipe


def _same_contract(actual: Any, expected: Any) -> bool:
    """Compare contract values without accepting JSON booleans as integers."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_same_contract(actual[key], expected[key]) for key in expected)
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_same_contract(a, b) for a, b in zip(actual, expected))
    return actual == expected


def validate_recipe_file(path: Path, *, admission: bool = False) -> dict[str, Any]:
    """Read and validate a bounded recipe, optionally requiring all source pins."""
    text = _read_text(Path(path), MAX_CONFIG_BYTES)
    recipe = _validate_recipe(_loads(text), admission=admission)
    literal = json.loads(text, parse_float=str)
    for family in literal["families"]:
        if not isinstance(family["weight"], str) or not re.fullmatch(r"[0-9]+\.[0-9]{6}", family["weight"]):
            raise ValueError("recipe weight token must use fixed six-decimal notation")
    match = re.fullmatch(r"(e16|e17|e18|e19|e20|e21|e22|e23)_recipe_(node1|bucket)\.json", Path(path).name)
    if match and (recipe["expert"] != match[1].upper() or recipe["profile"] != match[2]):
        raise ValueError("recipe filename and expert/profile differ")
    return recipe


def validate_config_set(configs_dir: Path) -> list[Path]:
    """Validate the exact 32-file set and each loader mix against its recipe."""
    configs_dir = Path(configs_dir)
    if ".." in configs_dir.parts or not _no_symlink(configs_dir) or not configs_dir.is_dir():
        raise ValueError("unsafe config directory")
    files = sorted(configs_dir.glob("*.json"))
    expected_names = {f"{expert}_{kind}_{profile}.json" for expert in specifications() for kind in ("recipe", "families") for profile in ("node1", "bucket")}
    if {path.name for path in files} != expected_names:
        raise ValueError("expected exactly thirty-two named JSON configs")
    for expert, spec in specifications().items():
        for profile in ("node1", "bucket"):
            recipe = validate_recipe_file(configs_dir / f"{expert}_recipe_{profile}.json")
            mix_path = configs_dir / f"{expert}_families_{profile}.json"
            validate_mix_file(mix_path)
            _, expected_mix = _recipe(expert, spec, profile, recipe["storage_root"])
            actual_mix = _loads(_read_text(mix_path, MAX_CONFIG_BYTES))
            if not _same_contract(actual_mix, expected_mix):
                raise ValueError("family mix differs from paired recipe")
    if scan_for_leaks(files, configs_dir):
        raise ValueError("config set leak scan failed")
    return files


def generate(output_dir: Path, node1_root: str = NODE1_ROOT, bucket_root: str = BUCKET_ROOT) -> list[Path]:
    """Write 32 deterministic configs inside this lane; never touch the roots."""
    output_dir = Path(output_dir)
    if ".." in output_dir.parts or not _no_symlink(output_dir) or not output_dir.resolve().is_relative_to(LANE_ROOT):
        raise ValueError("output directory must be inside the lane and have no symlinks")
    roots = {"node1": _root(node1_root), "bucket": _root(bucket_root, bucket=True)}
    payloads = []
    for expert, spec in specifications().items():
        for profile, root in roots.items():
            recipe, mixes = _recipe(expert, spec, profile, root)
            payloads.extend([(f"{expert}_recipe_{profile}.json", recipe), (f"{expert}_families_{profile}.json", mixes)])
    # Validate serialized content before creating any deliverable files.
    for _, payload in payloads:
        encoded = _dumps(payload) + "\n"
        if _text_leaks(encoded):
            raise ValueError("generated payload failed leak scan")
        if isinstance(payload, dict):
            _validate_recipe(_loads(encoded))
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / name).is_symlink() for name, _ in payloads):
        raise ValueError("output file cannot be a symlink")
    written = []
    for name, payload in payloads:
        path = output_dir / name
        if path.is_symlink():
            raise ValueError("output file cannot be a symlink")
        # Replace the directory entry rather than truncating a possible hardlink.
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output_dir, prefix=".recipe-", suffix=".json", delete=False) as stream:
                temporary = stream.name
                stream.write(_dumps(payload) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            temporary = None
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)
        if "_families_" in name:
            validate_mix_file(path)
        else:
            validate_recipe_file(path)
        written.append(path)
    if scan_for_leaks(written, output_dir):
        raise ValueError("generated configs failed leak scan")
    validate_config_set(output_dir)
    return written


def _safe_source_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or any(ord(char) < 32 or ord(char) == 127 for char in value) or "\\" in value or ":" in value or "%" in value:
        return False
    path = PurePosixPath(value)
    if path.is_absolute() or any(x in {".", "..", ""} for x in value.split("/")):
        return False
    if any(x.casefold() in EXCLUDED_COMPONENTS for x in path.parts):
        return False
    return path.suffix.lower() in TEXT_EXTENSIONS and path.suffix.lower() not in FORBIDDEN_EXTENSIONS


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def _ngrams(text: str) -> Iterable[bytes]:
    words = _words(text)
    for i in range(len(words) - 12):
        yield hashlib.sha256(" ".join(words[i:i + 13]).encode("utf-8")).digest()


def _eval_ngrams(path: Path) -> set[bytes]:
    text = _read_text(path, MAX_REFERENCE_BYTES)
    if not text.strip():
        raise ValueError("eval reference must be nonempty")
    result: set[bytes] = set()
    def include(text: str) -> None:
        for gram in _ngrams(text):
            result.add(gram)
            if len(result) > MAX_EVAL_NGRAMS:
                raise ValueError("eval ngram index exceeds supported bound")
    if path.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            if not line.strip():
                continue
            row = _loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError("eval JSONL rows require nonempty text")
            include(row["text"])
    else:
        include(text)
    if not result:
        raise ValueError("eval reference must contain at least 13 words")
    return result


def validate_corpus_jsonl(path: Path, recipe_path: Path, eval_reference: Path) -> list[dict[str, Any]]:
    """Stream bounded JSONL records against pinned provenance and eval 13-grams.

    Returns findings, never source text. Memory is bounded by one document plus
    the capped eval ngram index and exact-dedup digest set (up to 1M records).
    External near-dedup and tokenized manifest checks remain recipe gates.
    """
    path, recipe_path, eval_reference = Path(path), Path(recipe_path), Path(eval_reference)
    root = path.parent
    findings: list[dict[str, Any]] = []
    def add(kind: str, line: int = 0) -> None:
        if len(findings) < MAX_FINDINGS:
            findings.append(_finding(kind, path, root, line))
    try:
        recipe = validate_recipe_file(recipe_path)
        sources = {source["id"]: source for source in recipe["sources"]}
        if len(sources) != len(recipe["sources"]):
            raise ValueError("duplicate source IDs")
        for source in sources.values():
            if not isinstance(source.get("include_globs"), list) or not source["include_globs"]:
                raise ValueError("source missing allowlist")
        eval_grams = _eval_ngrams(eval_reference)
    except (OSError, ValueError, UnicodeError, KeyError, TypeError):
        add("invalid_recipe_or_eval_reference")
        return findings
    if ".." in path.parts or path.suffix.lower() != ".jsonl" or not _no_symlink(path) or not path.is_file():
        add("unreadable_or_unsafe_input")
        return findings
    seen: set[bytes] = set()
    count = 0
    try:
        with path.open("rb") as stream:
            for number in range(1, 1_000_002):
                line_bytes = stream.readline(MAX_TEXT_BYTES * 2 + 1)
                if not line_bytes:
                    break
                count += 1
                if count > 1_000_000:
                    add("record_limit_exceeded", number)
                    break
                if len(line_bytes) > MAX_TEXT_BYTES * 2:
                    add("oversized_record", number)
                    break
                if b"\x00" in line_bytes:
                    add("binary_record", number)
                    continue
                try:
                    row = _loads(line_bytes.decode("utf-8", errors="strict"))
                except (ValueError, UnicodeError):
                    add("invalid_jsonl", number)
                    continue
                required = {"text", "source_id", "source_path", "source_revision", "license", "attribution", "file_license_evidence"}
                if not isinstance(row, dict) or not required.issubset(row):
                    add("missing_provenance", number)
                    continue
                text = row["text"]
                if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > MAX_TEXT_BYTES or "\x00" in text:
                    add("invalid_or_oversized_text", number)
                    continue
                for kind in sorted(_json_leak_types(row)):
                    add(kind, number)
                source = sources.get(row["source_id"]) if isinstance(row["source_id"], str) else None
                if source is None:
                    add("unknown_source", number)
                    continue
                revision = source.get("revision")
                if not isinstance(revision, str) or not SHA_RE.fullmatch(revision):
                    add("unpinned_source", number)
                elif row["source_revision"] != revision:
                    add("revision_mismatch", number)
                source_license_hash = source.get("license_sha256")
                if not isinstance(source_license_hash, str) or not SHA256_RE.fullmatch(source_license_hash):
                    add("unpinned_license_evidence", number)
                license_id = row["license"]
                allowed = source.get("license")
                allowed = [allowed] if isinstance(allowed, str) else allowed
                if not isinstance(license_id, str) or license_id not in PERMISSIVE_LICENSES or not isinstance(allowed, list) or license_id not in allowed:
                    add("disallowed_license", number)
                evidence = row.get("file_license_evidence")
                if source["file_license_required"] and (not isinstance(evidence, dict) or set(evidence) != {"license", "license_sha256", "reviewed"} or evidence.get("reviewed") is not True or evidence.get("license") != license_id or evidence.get("license_sha256") != source_license_hash or not isinstance(evidence.get("license_sha256"), str) or not SHA256_RE.fullmatch(evidence["license_sha256"])):
                    add("missing_or_invalid_file_license_evidence", number)
                for header in re.findall(r"SPDX-License-Identifier:\s*([^\r\n]+)", text, flags=re.I):
                    header = header.strip().removesuffix("*/").strip()
                    identifiers = [part for part in re.split(r"\s+|[()]", header) if part and part not in {"AND", "OR"}]
                    if not identifiers or any(part not in PERMISSIVE_LICENSES for part in identifiers) or license_id not in identifiers:
                        add("file_license_override", number)
                if not isinstance(row["attribution"], str) or not row["attribution"].strip():
                    add("missing_attribution", number)
                if license_id == "CC-BY-4.0" and isinstance(row["attribution"], str) and "https://" not in row["attribution"]:
                    add("missing_cc_by_source_link", number)
                source_path = row["source_path"]
                if not _safe_source_path(source_path):
                    add("unsafe_source_path", number)
                elif not any(
                    fnmatch.fnmatchcase(source_path, pattern) and ("/" in pattern or "/" not in source_path)
                    for pattern in source["include_globs"]
                ) or any(
                    fnmatch.fnmatchcase(source_path, pattern) or fnmatch.fnmatchcase("x/" + source_path, pattern)
                    for pattern in source.get("exclude_globs", [])
                ):
                    add("source_path_not_allowed", number)
                normalized = " ".join(_words(text)).encode("utf-8")
                digest = hashlib.sha256(normalized).digest()
                if digest in seen:
                    add("duplicate_document", number)
                seen.add(digest)
                if any(gram in eval_grams for gram in _ngrams(text)):
                    add("eval_overlap_13gram", number)
                if len(findings) >= MAX_FINDINGS:
                    break
    except (OSError, ValueError, UnicodeError):
        add("unreadable_or_unsafe_input")
    if count == 0:
        add("empty_corpus")
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--output-dir", type=Path, default=DEFAULT_CONFIGS_DIR)
    gen.add_argument("--node1-root", default=NODE1_ROOT)
    gen.add_argument("--bucket-root", default=BUCKET_ROOT)
    validate = commands.add_parser("validate")
    validate.add_argument("--configs-dir", type=Path, default=DEFAULT_CONFIGS_DIR)
    scan = commands.add_parser("scan")
    scan.add_argument("--corpus", type=Path, required=True)
    scan.add_argument("--recipe", type=Path, required=True)
    scan.add_argument("--eval-reference", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            written = generate(args.output_dir, args.node1_root, args.bucket_root)
            print(json.dumps({"generated_files": len(written), "cpu_only": True}))
            return 0
        if args.command == "scan":
            findings = validate_corpus_jsonl(args.corpus, args.recipe, args.eval_reference)
            print(json.dumps({"findings": findings, "pass": not findings}))
            return int(bool(findings))
        files = validate_config_set(args.configs_dir)
        findings = scan_for_leaks(files, args.configs_dir)
        print(json.dumps({"validated_files": len(files), "findings": findings, "corpus_admitted": False}))
        return int(bool(findings))
    except (OSError, ValueError, UnicodeError, TypeError):
        # Do not emit exception strings: an offending path or token can be secret.
        print(json.dumps({"error": "validation_failed", "pass": False}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
