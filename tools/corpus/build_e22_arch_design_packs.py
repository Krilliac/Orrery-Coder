"""Offline E22 architecture packer and shared Wave-3 candidate JSONL writer."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import stat
import sys
from typing import Callable, Iterator
import unicodedata
import uuid
import zlib


LANE = Path(__file__).resolve().parent
WAVE3_CONFIGS_DIR = LANE / "configs" / "wave3_e16_e23"
MIB = 1 << 20
MAX_LINE = 2 * MIB
MAX_EVAL_GRAMS = 250_000
MAX_DIGESTS = 1_000_000
MAX_SHARDS = 32_768
HEX40 = re.compile("[0-9a-f]{40}")
HEX64 = re.compile("[0-9a-f]{64}")
TEXT_SUFFIXES = frozenset("""
.md .rst .txt .adoc .py .c .cc .cpp .h .hpp .rs .go .sh .yaml .yml .json .toml
.tf .hcl .hlsl .glsl .wgsl .vert .frag .comp .cu .cuh .hip .cmake .cs .usf .ush
.java .kt .kts .scala .sbt .groovy .gradle .xml .properties .proto .csproj .props
.targets .sln .ps1 .psm1 .psd1 .idl .rc .sql .v .sv .vh .svh .vhd .vhdl .s .asm
.ld .dts .dtsi .conf .cfg .ini .ipynb
""".split())
EXCLUDED = frozenset("""
.git assets build checkpoints datasets dependencies dist extern external generated
models node_modules third-party third_party thirdparty vendor vendored weights
testdata fixtures benchmarks humaneval mbpp cryptanalysis attacks exploits
""".split())
FORBIDDEN_WEIGHT_SUFFIXES = frozenset({
    ".pt", ".pth", ".safetensors", ".gguf", ".bin", ".onnx", ".ckpt",
    ".pkl", ".pickle", ".npy", ".npz", ".dll", ".so", ".exe",
})
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
MODEL_SUFFIX = re.compile(
    r"\.(?:pt|pth|gguf|safetensors|ckpt|onnx|bin|pkl|pickle|npy|npz|dll|so|exe)(?:\.|/|$)",
    re.I,
)
REQUIRED = frozenset((
    "text", "source_id", "source_path", "source_revision",
    "license", "attribution", "file_license_evidence",
))
OPTIONAL = frozenset(("notice", "license_text", "synthetic", "generated", "provenance"))


@dataclass(frozen=True)
class Source:
    license: str
    prefixes: tuple[str, ...]
    tags: tuple[str, ...]
    excluded: tuple[str, ...] = ()


SOURCES = {
    "kubernetes/enhancements": Source(
        "Apache-2.0", ("keps/",),
        ("architecture", "design-proposals", "distributed-systems"),
    ),
    "open-telemetry/opentelemetry-specification": Source(
        "Apache-2.0", ("specification/",),
        ("observability", "specifications", "system-design"),
    ),
    "googleapis/googleapis": Source(
        "Apache-2.0", ("google/api/", "google/longrunning/"),
        ("api-design", "service-contracts"),
    ),
}

# SHA-256 of the versioned Wave-3 contracts after removing only the variable
# fields in load_pins(). This keeps both storage profiles usable offline and
# fails closed if any source, admission rule, weight or family changes.
CONTRACTS = {
    "E22": "25afb030d310d15c3f86601a73ab3875558f58d6c366e425cee10f580a777d76",
    "E23": "29d0aa55fc68733998cf021bd663c31b464b5dabc7c68fa811e8399c55db6a28",
}


class Invalid(ValueError):
    """Fixed reason code only. Never interpolate paths or candidate data."""


def default_recipe_path(expert: str) -> Path:
    return WAVE3_CONFIGS_DIR / f"{expert.lower()}_recipe_node1.json"


def encode(obj) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Invalid("duplicate_json_key")
        result[key] = value
    return result


def finite_number(token):
    value = float(token)
    if not math.isfinite(value):
        raise Invalid("nonfinite_json")
    return value


def decode(data: bytes) -> dict:
    try:
        row = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=finite_number,
            parse_float=finite_number,
        )
    except Invalid:
        raise
    except (ValueError, RecursionError):
        raise Invalid("invalid_json") from None
    if not isinstance(row, dict):
        raise Invalid("invalid_json_object")
    return row


def family_name(expert: str, source_id: str) -> str:
    return expert.lower() + "_" + re.sub("[^a-z0-9]+", "_", source_id.lower()) + "_clean"


def _is_link_or_reparse(path: Path) -> bool:
    if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
        return True
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT
    )


def _has_forbidden_weight_suffix(path: Path) -> bool:
    return any(
        s.lower() in FORBIDDEN_WEIGHT_SUFFIXES
        for cur in (path, *path.parents)
        for s in cur.suffixes
    )


def check_path(path: Path, *, output=False) -> Path:
    """Only ordinary local paths. Never follow redirects or use recipe output roots."""
    raw = str(path)
    if (
        not raw
        or raw.replace("/", "\\").startswith("\\\\")
        or ".." in path.parts
        or ".." in raw.replace("\\", "/").split("/")
        or path.drive.startswith("\\\\")
        or (path.drive and not path.root)
        or ":" in raw.replace("\\", "/")[len(path.drive):]
        or _has_forbidden_weight_suffix(path)
    ):
        raise Invalid("unsafe_path")
    abs_path = path.absolute()
    if (
        any(
            ":" in part or part.endswith((" ", ".")) or Path(part).is_reserved()
            for part in abs_path.parts[1:]
        )
        or _has_forbidden_weight_suffix(abs_path)
        or MODEL_SUFFIX.search(abs_path.as_posix())
    ):
        raise Invalid("unsafe_path")
    if any(_is_link_or_reparse(p) for p in (abs_path, *abs_path.parents)):
        raise Invalid("redirected_path")
    resolved = abs_path.resolve()
    if _has_forbidden_weight_suffix(resolved):
        raise Invalid("unsafe_path")
    if output:
        if resolved == LANE or not abs_path.parent.is_dir() or abs_path.exists():
            raise Invalid("output_must_be_new_in_lane_with_existing_parent")
    elif not abs_path.is_file():
        raise Invalid("missing_input_file")
    return abs_path


def bounded_file(path: Path, extensions: tuple[str, ...], limit: int) -> bytes:
    if path.suffix.lower() not in extensions:
        raise Invalid("invalid_file_type")
    with check_path(path).open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or b"\x00" in data:
        raise Invalid("oversized_or_binary_file")
    return data


def load_pins(data: bytes, expert: str, sources: dict[str, Source]) -> dict[str, tuple[str, str]]:
    """Accept a Wave-3 recipe or its minimal {expert, sources} pin projection."""
    config = decode(data)
    if config.get("expert") != expert or not isinstance(config.get("sources"), list):
        raise Invalid("wrong_recipe")
    compact = set(config) == {"expert", "sources"}
    pins = {}
    seen = set()
    for item in config["sources"]:
        if not isinstance(item, dict):
            raise Invalid("invalid_source")
        key = item.get("id")
        if not isinstance(key, str) or key not in sources or key in seen:
            raise Invalid("unknown_or_duplicate_source")
        seen.add(key)
        if item.get("license") != sources[key].license:
            raise Invalid("recipe_license_mismatch")
        if "revision" not in item or "license_sha256" not in item:
            raise Invalid("missing_pin_fields")
        revision, digest = item.pop("revision"), item.pop("license_sha256")
        if compact and set(item) != {"id", "license"}:
            raise Invalid("unexpected_pin_fields")
        if revision is None and digest is None:
            continue
        if not (
            isinstance(revision, str) and HEX40.fullmatch(revision)
            and isinstance(digest, str) and HEX64.fullmatch(digest)
        ):
            raise Invalid("invalid_source_pin")
        pins[key] = revision, digest
    if not compact:
        profile = config.pop("profile", None)
        root = config.pop("storage_root", None)
        if (
            profile not in ("node1", "bucket")
            or not isinstance(root, str)
            or not re.fullmatch(r"(?:/[\w-]+)+", root, flags=re.ASCII)
            or (profile == "bucket" and not re.fullmatch(r"/bucket/[\w-]+", root))
            or not isinstance(config.get("families"), list)
        ):
            raise Invalid("invalid_recipe_profile")
        for family in config["families"]:
            if (
                not isinstance(family, dict)
                or not isinstance(family.get("name"), str)
                or family.pop("manifest", None) != f"{root}/data/{family['name']}/manifest.json"
            ):
                raise Invalid("invalid_recipe_manifest")
        if hashlib.sha256(encode(config)).hexdigest() != CONTRACTS[expert]:
            raise Invalid("recipe_policy_mismatch")
    return pins


def words(text: str) -> Iterator[str]:
    folded = unicodedata.normalize("NFKC", text).casefold()
    for match in re.finditer(r"\w+", folded):
        yield match[0]


def grams(text: str, content=None) -> Iterator[bytes]:
    window = deque(maxlen=13)
    for word in words(text):
        if content is not None:
            if window:
                content.update(b" ")
            content.update(word.encode())
        window.append(word)
        if len(window) == 13:
            yield hashlib.sha256(" ".join(window).encode()).digest()


def eval_index(data: bytes, suffix: str) -> set[bytes]:
    result = set()
    try:
        if suffix == ".jsonl":
            texts = (decode(line).get("text") for line in data.splitlines() if line.strip())
        else:
            texts = (data.decode("utf-8"),)
        for text in texts:
            if not isinstance(text, str) or not text.strip() or "\x00" in text:
                raise Invalid("invalid_eval_reference")
            for gram in grams(text):
                result.add(gram)
                if len(result) > MAX_EVAL_GRAMS:
                    raise Invalid("eval_index_limit")
    except UnicodeError:
        raise Invalid("invalid_eval_reference") from None
    if not result:
        raise Invalid("eval_requires_13_words")
    return result


def records(path: Path) -> Iterator[bytes | None]:
    """A damaged or oversized physical line must never become a second row."""
    if not path.name.lower().endswith((".jsonl", ".jsonl.gz")):
        raise Invalid("expected_jsonl_or_jsonl_gz")
    checked = check_path(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(checked, "rb") as stream:
        while line := stream.readline(MAX_LINE + 1):
            if len(line) > MAX_LINE:
                while line and not line.endswith(b"\n"):
                    line = stream.readline(MAX_LINE + 1)
                yield None
            else:
                yield line


def _matches_prefix(value: str, prefix: str) -> bool:
    if "/" not in prefix:
        return "/" not in value and value.startswith(prefix)
    return value.startswith(prefix)


def allowed_path(value: str, source: Source) -> bool:
    if len(value) > 4096 or not any(_matches_prefix(value, p) for p in source.prefixes):
        return False
    if unicodedata.normalize("NFKC", value) != value:
        return False
    parts = value.split("/")
    return (
        not any(ch in value for ch in "\\:%")
        and not MODEL_SUFFIX.search(value)
        and all(
            part
            and not part.endswith((".", " "))
            and not part.startswith(".")
            and part.casefold() not in EXCLUDED
            and part.casefold() not in source.excluded
            for part in parts
        )
        and Path(parts[-1]).suffix.lower() in TEXT_SUFFIXES
    )


LEAK = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]{1,40} )?PRIVATE KEY(?: BLOCK)?-----"
    r"|(?:^|[^A-Za-z0-9_])[\"']?(?:[A-Za-z0-9_]{1,64}[_-])?"
    r"(?:aws_secret_access_key|db_password|password|passwd|api[_-]?key|"
    r"(?:access|auth|refresh|session)[_-]?token|hf[_-]?token|client[_-]?secret|"
    r"secret(?:[_-]?access)?(?:[_-]?key)?|token|authorization|signature)"
    r"[\"']?\s*[=:]\s*[\"']?[^\s\"',;}{]{6,}"
    r"|\b(?:bearer\s+[\w.+/=-]{8,}|hf_[\w-]{20,}|gh[pousr]_[\w-]{20,}|github_pat_\w{20,}|"
    r"glpat-[\w-]{20,}|xox[baprs]-[\w-]{10,}|AIza[\w-]{35}|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}|sk-[\w-]{20,})"
    r"|https?://[^/\s@]+@"
    r"|(?<![a-z0-9])[a-z]:[\\/]|\\\\[^\\\s]+\\"
    r"|(?:(?<![a-z0-9_./-])|(?<=/mnt/[a-z])|(?<=/var))/(?:home|users|root)/[\w.-]+"
    r"|\bfile://"
    r"|[\w.+%-]@[\w-]+(?:\.[\w-]+)+"
    r"|\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?:\.\d{1,3})?\b"
    r"|\b[A-Z0-9-]{1,63}\.(?:internal|local|lan)\b",
    re.I,
)
RESTRICTED = re.compile(
    r"\b(?:no[-_ ]?(?:(?:ai|ml|model|machine learning)[- _]?)?(?:train(?:ing)?|ai|ml)"
    r"|not (?:(?:licensed|permitted|allowed|to be used) )?for (?:[\w-]+ ){0,4}training"
    r"|(?:do not|must not|may not|cannot) (?:[\w-]+ ){0,6}train(?:ing)?"
    r"|training (?:is )?(?:prohibited|forbidden|not (?:allowed|permitted))"
    r"|non[- ]?commercial (?:use )?only|internal use only|confidential and proprietary|no redistribution"
    r"|(?:licen[cs]e[ \t]*:[ \t]*|licen[cs]ed under (?:the )?)"
    r"(?:GNU|[AL]?GPL(?:v?\d+)?|proprietary|CC-BY-(?:NC|ND|SA)|MPL|EPL|BUSL|SSPL)"
    r"|GNU (?:Affero |Lesser )?General Public License"
    r"|(?:auto[- ]?|machine[- ]?|ai[- ]?)generated|generated by|do not edit"
    r"|synthetic (?:data|text|content)|credential dumps?|exploit payloads?|cryptanalysis)\b",
    re.I,
)
SPDX = re.compile(r"SPDX-License-Identifier[ \t]*:([^\r\n]*)", re.I)
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")


def screen(value: str, license_id: str, extra: Callable[[str], str | None]) -> None:
    value = unicodedata.normalize("NFKC", value)
    if LEAK.search(value):
        raise Invalid("private_or_secret")
    for header in SPDX.finditer(value):
        if header[1].strip().removesuffix("*/").strip() != license_id:
            raise Invalid("conflicting_spdx")
    if RESTRICTED.search(value):
        raise Invalid("restricted_or_generated")
    if reason := extra(value):
        raise Invalid(reason)


def admit(row, expert, sources, pins, extra, held_out, seen):
    if not REQUIRED <= row.keys():
        raise Invalid("missing_provenance")
    if row.keys() - REQUIRED - OPTIONAL:
        raise Invalid("unexpected_fields")
    if (
        row.get("synthetic", False) is not False
        or row.get("generated", False) is not False
        or row.get("provenance", "human") != "human"
    ):
        raise Invalid("nonhuman_origin")
    key = row["source_id"]
    if not isinstance(key, str) or key not in sources:
        raise Invalid("unknown_source")
    if key not in pins:
        raise Invalid("unpinned_source")
    source = sources[key]
    revision, receipt = pins[key]
    if row["source_revision"] != revision:
        raise Invalid("revision_mismatch")
    if row["license"] != source.license:
        raise Invalid("disallowed_license")
    evidence = row["file_license_evidence"]
    if (
        not isinstance(evidence, dict)
        or evidence.get("reviewed") is not True
        or evidence != {"license": source.license, "license_sha256": receipt, "reviewed": True}
    ):
        raise Invalid("invalid_license_evidence")
    for field in ("source_path", "attribution", "text", "notice", "license_text"):
        if field in row:
            value = row[field]
            if not isinstance(value, str) or not value.strip() or CONTROL.search(value):
                raise Invalid("invalid_" + field)
            if field == "source_path" and (
                "\n" in value or "\r" in value or "\t" in value or not allowed_path(value, source)
            ):
                raise Invalid("unsafe_source_path")
            if field == "text" and len(value.encode()) > MIB:
                raise Invalid("oversized_text")
            if field == "license_text" and hashlib.sha256(value.encode()).hexdigest() != receipt:
                raise Invalid("license_text_mismatch")
            screen(value, source.license, extra)

    text = row["text"]
    content = hashlib.sha256()
    if any(gram in held_out for gram in grams(text, content)):
        raise Invalid("eval_overlap_13gram")
    digest = content.digest()
    if digest == hashlib.sha256().digest():
        raise Invalid("no_words")
    if digest in seen:
        raise Invalid("duplicate_document")
    group = hashlib.sha256(f"3811\n{key}\n{revision}".encode()).digest()
    split = "validation" if int.from_bytes(group[:8], "big") % 100 == 0 else "train"
    family = family_name(expert, key)
    payload = encode(
        dict(
            row,
            expert=expert,
            family=family,
            tags=source.tags,
            split=split,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            normalized_sha256=digest.hex(),
        )
    ) + b"\n"
    if len(payload) > MAX_LINE:
        raise Invalid("oversized_output")
    return family, split, payload, digest


class Shards:
    """Use the same bytes for dry-run accounting, on-disk shards and digests."""

    def __init__(self, root: Path | None, limit: int):
        self.root = root
        self.limit = limit
        self.active = {}
        self.files = []
        self.parts = Counter()

    def close_file(self, key):
        info, sha, stream = self.active.pop(key)
        if stream is not None:
            stream.close()
        info["sha256"] = sha.hexdigest()

    def write(self, family: str, split: str, payload: bytes):
        key = (family, split)
        if key in self.active and self.active[key][0]["bytes"] + len(payload) > self.limit:
            self.close_file(key)
        if key not in self.active:
            if len(self.files) >= MAX_SHARDS:
                raise Invalid("shard_count_limit")
            name = f"{family}/{split}-{self.parts[key]:05}.jsonl"
            self.parts[key] += 1
            info = dict(path=name, family=family, split=split, rows=0, bytes=0)
            stream = None
            if self.root is not None:
                path = self.root / name
                path.parent.mkdir(exist_ok=True)
                stream = path.open("xb")
            self.files.append(info)
            self.active[key] = info, hashlib.sha256(), stream
        info, sha, stream = self.active[key]
        if stream is not None:
            stream.write(payload)
        sha.update(payload)
        info["rows"] += 1
        info["bytes"] += len(payload)

    def close(self):
        for key in list(self.active):
            self.close_file(key)


def read_index(paths: list[Path]) -> tuple[set[bytes], list[str]]:
    seen = set()
    receipts = []
    for path in paths:
        if path.suffix.lower() != ".sha256":
            raise Invalid("expected_sha256_index")
        sha = hashlib.sha256()
        with check_path(path).open("rb") as stream:
            if not stream.peek(1):
                raise Invalid("empty_dedup_index")
            while line := stream.readline(67):
                if not re.fullmatch(rb"[a-f0-9]{64}(?:\r?\n)?", line):
                    raise Invalid("invalid_dedup_index")
                sha.update(line)
                seen.add(bytes.fromhex(line.decode("ascii")))
                if len(seen) > MAX_DIGESTS:
                    raise Invalid("dedup_index_limit")
        receipts.append(sha.hexdigest())
    return seen, receipts


def pack(args, root, sources, pins, extra, held_out):
    seen, prior_hashes = read_index(args.dedup_against)
    counts = Counter()
    rejected = Counter()
    by_family = Counter()
    writer = Shards(root, args.shard_bytes)
    index_sha = hashlib.sha256()
    index = (root / "normalized.sha256").open("xb") if root else nullcontext()
    try:
        with index as hashes:
            for path in args.input:
                for line in records(path):
                    counts["read"] += 1
                    if line is None:
                        rejected["oversized_record"] += 1
                        continue
                    try:
                        family, split, payload, digest = admit(
                            decode(line), args.expert, sources, pins, extra, held_out, seen
                        )
                    except Invalid as exc:
                        rejected[str(exc)] += 1
                        continue
                    if len(seen) >= MAX_DIGESTS:
                        raise Invalid("dedup_index_limit")
                    seen.add(digest)
                    writer.write(family, split, payload)
                    entry = digest.hex().encode("ascii") + b"\n"
                    index_sha.update(entry)
                    if hashes is not None:
                        hashes.write(entry)
                    counts[split] += 1
                    by_family[family] += 1
    finally:
        writer.close()
    return dict(
        schema="offline_text_jsonl_v1",
        expert=args.expert,
        stage="private_candidates",
        complete=False,
        training_ready=False,
        read=counts["read"],
        accepted=counts["train"] + counts["validation"],
        rejected=sum(rejected.values()),
        rejection_counts=dict(rejected),
        families=dict(by_family),
        splits={key: counts[key] for key in ("train", "validation")},
        shards=writer.files,
        normalized_index={"path": "normalized.sha256", "sha256": index_sha.hexdigest()},
        prior_index_sha256=prior_hashes,
        eval_ngrams=len(held_out),
        remaining_gates=[
            "source_and_rights_verification",
            "global_and_near_dedup",
            "full_eval_and_privacy_review",
            "tokenization_and_trainer_manifest",
        ],
    )


@contextmanager
def staging_directory(destination: Path):
    # On sandboxed Windows, 0o700 temp dirs can deny the creating process
    # access. Inherit the parent ACL there and restrict POSIX to owner.
    root = destination.parent / (".pack-" + uuid.uuid4().hex[:16])
    root.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    try:
        yield root
    finally:
        if root.exists() and not _is_link_or_reparse(root):
            shutil.rmtree(root)


def execute(args, sources, extra) -> int:
    if args.shard_bytes < 1:
        raise Invalid("invalid_shard_bytes")
    recipe = bounded_file(args.recipe, (".json",), 4 * MIB) if args.recipe else None
    pins = load_pins(recipe, args.expert, sources) if recipe is not None else {}
    if not args.input:
        if not args.dry_run or args.eval_reference or args.dedup_against:
            raise Invalid("input_required")
        print(
            encode(
                dict(
                    expert=args.expert,
                    dry_run=True,
                    mode="plan",
                    published=False,
                    sources=[
                        dict(
                            source_id=key,
                            license=source.license,
                            pinned=key in pins,
                            family=family_name(args.expert, key),
                            prefixes=source.prefixes,
                        )
                        for key, source in sources.items()
                    ],
                    requires=["pinned_recipe", "eval_reference", "reviewed_jsonl"],
                )
            ).decode()
        )
        return 0
    if not pins:
        raise Invalid("pinned_recipe_required")
    if not args.eval_reference:
        raise Invalid("eval_reference_required")
    if not args.output_dir and not args.dry_run:
        raise Invalid("output_dir_required")
    destination = check_path(args.output_dir, output=True) if args.output_dir else None
    reference = bounded_file(args.eval_reference, (".jsonl", ".txt"), 8 * MIB)
    held_out = eval_index(reference, args.eval_reference.suffix.lower())
    staging = nullcontext() if args.dry_run else staging_directory(destination)
    with staging as root:
        report = pack(args, root, sources, pins, extra, held_out)
        report["recipe_sha256"] = hashlib.sha256(recipe).hexdigest()
        report["eval_sha256"] = hashlib.sha256(reference).hexdigest()
        blocked = not report["accepted"] or (args.fail_on_reject and report["rejected"] > 0)
        if root and not blocked:
            (root / "manifest.json").write_bytes(encode(report) + b"\n")
            check_path(destination, output=True)
            root.rename(destination)
    print(encode(dict(report, dry_run=args.dry_run, published=not args.dry_run and not blocked)).decode())
    return 1 if blocked else 0


def run_cli(
    expert: str,
    sources: dict[str, Source],
    extra: Callable[[str], str | None],
    argv: list[str] | None = None,
) -> int:
    default_rec = default_recipe_path(expert)
    parser = argparse.ArgumentParser(
        description=f"Stage private, reviewed {expert} text by Wave-3 family. No downloads or tokenization.",
        allow_abbrev=False,
    )
    parser.set_defaults(expert=expert)
    parser.add_argument(
        "--input", action="append", type=Path, default=[],
        help="Reviewed UTF-8 .jsonl or .jsonl.gz (repeatable)",
    )
    parser.add_argument(
        "--recipe", type=Path, default=default_rec if default_rec.is_file() else None,
        help="Wave-3 recipe or compact source pins (.json)",
    )
    parser.add_argument("--eval-reference", type=Path, help="Required held-out .txt or .jsonl")
    parser.add_argument(
        "--dedup-against", type=Path, action="append", default=[],
        help="Prior normalized.sha256 index (repeatable)",
    )
    parser.add_argument("--output-dir", type=Path, help="New output directory")
    parser.add_argument(
        "--shard-bytes", type=int, default=64 * MIB,
        help="Soft shard size in bytes, never split a document",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Count and hash without writing. With no input, show the source plan",
    )
    parser.add_argument("--fail-on-reject", action="store_true", help="Refuse partial packs")
    try:
        return execute(parser.parse_args(argv), sources, extra)
    except Invalid as exc:
        reason = str(exc)
    except (OSError, EOFError, zlib.error, ValueError, OverflowError, RecursionError):
        reason = "invalid_or_unreadable_data_or_destination"
    print(encode(dict(error=reason, published=False)).decode(), file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    return run_cli("E22", SOURCES, lambda value: None, argv)


if __name__ == "__main__":
    raise SystemExit(main())
