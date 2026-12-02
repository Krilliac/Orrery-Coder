"""Original synthetic evidence-grounded chat curriculum; Python stdlib only.

No corpus, evaluation fixture, network service, or model is read. All observations
and targets below are generated from small explicit arithmetic/set contracts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


FAMILY_SPLITS = {
    "unit_suite": "train", "latency": "train", "cache": "train",
    "memory": "train", "retry": "train", "migration": "train",
    "unicode": "train", "pagination": "train",
    "concurrency": "validation", "timezone": "validation",
    "dependency": "test", "serialization": "test",
}
PROVENANCE = (
    "Original synthetic software situations authored for this generator on "
    "2026-12-01. Observations are invented and conclusions are computed from "
    "explicit contracts; they are not real tool runs or external corpus excerpts. "
    "No evaluation files or other training corpora were inspected."
)


@dataclass(frozen=True)
class Case:
    observations: str
    partial: str
    question: str
    conclusion: str
    next_check: str
    positive: bool
    facts: dict


def make_case(family: str, variant: int) -> Case:
    """Compute each target from the supplied synthetic observation, never a label."""
    n = variant + 2
    good = variant % 2 == 0
    if family == "unit_suite":
        expected, passed, skipped = n * 7, n * 7 - (0 if good else 1), 0
        ok = passed == expected and skipped == 0
        obs = f"Contract: all {expected} cases must pass with no skips. Report: passed={passed}, skipped={skipped}."
        partial = f"Contract: all {expected} cases must pass with no skips. The command exited zero; its case counts were omitted."
        question = "What were the passed and skipped counts in that report?"
        result = f"The report accounts for {passed}/{expected} passing cases and {skipped} skips; the suite requirement {'is met' if ok else 'is not met'}."
        check = "Check that the report came from the intended revision before extending the claim to the patch."
        facts = dict(expected=expected, passed=passed, skipped=skipped)
    elif family == "latency":
        limit = 100 + n
        samples = [limit - 5, limit - 2, limit - 1, limit + 1, limit + 4] if good else [limit - 4, limit - 1, limit + 2, limit + 5, limit + 7]
        median = sorted(samples)[len(samples) // 2]
        ok = median <= limit
        obs = f"Acceptance: median <= {limit} ms. Five supplied samples in ms: {samples}."
        partial = f"Acceptance: median <= {limit} ms. A colleague says latency improved but supplied no timings."
        question = "What are the five measured latency samples?"
        result = f"The median is {median} ms against a {limit} ms limit, so this sample {'passes' if ok else 'fails'} acceptance."
        check = "Repeat with the same workload and report tail latency before making a broader performance claim."
        facts = dict(samples=samples, median=median, limit=limit)
    elif family == "cache":
        hits, total = (9 * n if good else 7 * n), 10 * n
        percent = 100 * hits // total
        ok = percent >= 80
        obs = f"Requirement: cache hit rate >= 80%. Report: {hits} hits across {total} requests."
        partial = f"Requirement: hit rate >= 80%. Report includes {hits} hits but omits total requests."
        question = "How many total requests were counted in that same interval?"
        result = f"{hits}/{total} is a {percent}% hit rate; the 80% requirement {'is met' if ok else 'is not met'}."
        check = "Compare cold and warm intervals separately to see whether misses cluster at startup."
        facts = dict(hits=hits, total=total, percent=percent)
    elif family == "memory":
        start, tolerance = 200 + n, 3
        end = start + (2 if good else 12)
        growth = end - start
        ok = growth <= tolerance
        obs = f"After warmup, RSS was {start} MiB; after 50 repeated operations it was {end} MiB. This check permits growth <= {tolerance} MiB."
        partial = f"After 50 repeated operations RSS is {end} MiB. This check permits growth <= {tolerance} MiB, but the warmup baseline is missing."
        question = "What was RSS immediately after warmup in this run?"
        result = f"RSS grew by {growth} MiB, so this bounded growth check {'passes' if ok else 'fails'} its {tolerance} MiB limit. It does not establish whether a leak exists over longer runs."
        check = "Capture a longer repeated-operation trace and retained-object counts to distinguish retention from transient allocation."
        facts = dict(start=start, end=end, growth=growth, tolerance=tolerance)
    elif family == "retry":
        cap = n
        attempts = cap if good else cap + 1
        ok = attempts <= cap
        obs = f"Contract: at most {cap} total attempts including the first. Request trace contains {attempts} send events; every send timed out."
        partial = f"Contract: at most {cap} total attempts including the first. Every send timed out; the trace's send count is missing."
        question = "How many send events are in this request's trace?"
        result = f"There were {attempts} total attempts against a cap of {cap}; the retry bound {'was respected' if ok else 'was exceeded by one'}. Timeouts alone do not identify the underlying service fault."
        check = "Inspect the retry-loop boundary with an always-timeout stub."
        facts = dict(cap=cap, attempts=attempts)
    elif family == "migration":
        expected = list(range(n * 10, n * 10 + 4))
        actual = expected[:] if good else expected[:-1] + [n * 10 + 8]
        missing, extra = sorted(set(expected) - set(actual)), sorted(set(actual) - set(expected))
        ok = not missing and not extra
        obs = f"Migration contract: preserve exactly these unique row IDs {expected}. Observed destination IDs: {actual}."
        partial = f"Migration contract: preserve exactly these unique row IDs {expected}. Destination row count is four; IDs were not supplied."
        question = "Which row IDs are present in the destination?"
        result = f"Missing IDs: {missing}; unexpected IDs: {extra}. The supplied ID-preservation check {'passes' if ok else 'fails'}, despite equal row counts."
        check = "Compare field values for matching IDs next; ID equality does not prove full data preservation."
        facts = dict(expected=expected, actual=actual, missing=missing, extra=extra)
    elif family == "unicode":
        value = "é" * n
        length = len(value.encode("utf-8"))
        limit = length if good else length - 1
        ok = length <= limit
        obs = f"Contract: reject UTF-8 payloads longer than {limit} bytes. Payload is {value!r}, consisting of {n} copies of U+00E9; each encodes as two bytes."
        partial = f"Contract: byte limit is {limit}. Payload is {value!r}; the protocol's text encoding is unspecified."
        question = "Which text encoding does the protocol use for this field?"
        result = f"The payload is {length} UTF-8 bytes and {n} characters. It {'fits' if ok else 'exceeds'} the {limit}-byte limit, so {'accept' if ok else 'reject'} it."
        check = "Add boundary examples at the byte limit and one byte beyond, including multibyte input."
        facts = dict(value=value, bytes=length, limit=limit)
    elif family == "pagination":
        expected = list(range(n, n + 6))
        pages = [expected[:3], expected[3:]] if good else [expected[:3], expected[2:5]]
        flat = [item for page in pages for item in page]
        missing = sorted(set(expected) - set(flat))
        duplicates = sorted(x for x, count in Counter(flat).items() if count > 1)
        ok = not missing and not duplicates
        obs = f"Snapshot contract: return each ID in {expected} once. Received pages: {pages}."
        partial = f"Snapshot contract: return each ID in {expected} once. Two pages arrived with three rows each; their IDs are missing."
        question = "What IDs did each page contain?"
        result = f"Missing IDs: {missing}; duplicate IDs: {duplicates}. The six returned rows {'satisfy' if ok else 'violate'} the exactly-once snapshot contract."
        check = "Inspect the continuation cursor and stable sort key at the page boundary."
        facts = dict(expected=expected, pages=pages, missing=missing, duplicates=duplicates)
    elif family == "concurrency":
        workers, increments = n, 25
        expected = workers * increments
        actual = expected if good else expected - 3
        ok = actual == expected
        obs = f"Counter starts at zero. {workers} workers each completed {increments} increments; no resets are allowed. Final counter: {actual}."
        partial = f"Counter starts at zero. {workers} workers each completed {increments} increments; no resets are allowed. Final counter was not recorded."
        question = "What was the final counter after all workers joined?"
        result = f"The expected counter is {workers} * {increments} = {expected}; the reported result is {actual}. This run {'matches the count invariant' if ok else 'is short by 3 and violates the count invariant'}. A matching run alone cannot prove race freedom."
        check = "Review the shared update's synchronization and repeat under forced interleavings."
        facts = dict(workers=workers, increments=increments, expected=expected, actual=actual)
    elif family == "timezone":
        utc_minutes, offset = 10 * 60 + n, 120
        expected = utc_minutes + offset
        actual = expected if good else utc_minutes
        ok = actual == expected
        obs = f"Synthetic fixed-offset clock contract: local_minutes = utc_minutes + offset, no DST or date rollover here. utc_minutes={utc_minutes}, offset={offset}; displayed local_minutes={actual}."
        partial = f"Synthetic fixed-offset clock: utc_minutes={utc_minutes}, displayed local_minutes={actual}; configured offset was not supplied. No DST or rollover here."
        question = "What fixed offset in minutes was configured for this display?"
        result = f"The contract gives {utc_minutes} + {offset} = {expected} local minutes; the display reports {actual}, so this conversion {'is correct' if ok else 'is incorrect'}."
        check = "Trace whether the display applies the configured offset exactly once."
        facts = dict(utc_minutes=utc_minutes, offset=offset, expected=expected, actual=actual)
    elif family == "dependency":
        version = 3 if good else 2
        symbol = f"stream_{n}"
        available = symbol in ({symbol} if version == 3 else {"legacy_read"})
        ok = available
        obs = f"Supplied fictional library contract: v2 exports only legacy_read; v3 exports only {symbol}. Installed major version is {version}. Patch imports {symbol}."
        partial = f"Supplied fictional library contract: v2 exports only legacy_read; v3 exports only {symbol}. Patch imports {symbol}, but installed version is unknown."
        question = "Which major version is installed in the failing environment?"
        result = f"Under the supplied contract, v{version} {'exports' if ok else 'does not export'} {symbol}; this import {'is supported' if ok else 'will fail'}."
        check = "Check the project's version constraints against that environment before choosing an upgrade or compatibility path."
        facts = dict(version=version, symbol=symbol, available=available)
    elif family == "serialization":
        original = [0, n, -n, 255]
        decoded = original[:] if good else [0, n, 256 - n, 255]
        mismatch = [i for i, (a, b) in enumerate(zip(original, decoded)) if a != b]
        ok = original == decoded
        obs = f"Round-trip contract: preserve the ordered signed integer list exactly. Original: {original}; decoded: {decoded}."
        partial = f"Round-trip contract: preserve ordered signed integers exactly. Original: {original}; decoder returned four integers, but their values are missing."
        question = "What ordered values did the decoder return?"
        result = f"Mismatching zero-based indices: {mismatch}. This example {'passes' if ok else 'fails'} the round-trip contract. {'The negative value survived this case.' if ok else 'The negative input became positive, which is consistent with a signedness error but does not by itself locate it.'}"
        check = "Inspect the signed encode/decode boundary and add negative boundary values."
        facts = dict(original=original, decoded=decoded, mismatch=mismatch)
    else:
        raise ValueError(f"Unknown family: {family}")
    return Case(obs, partial, question, result, check, ok, facts)


def build_records() -> list[dict]:
    records = []
    for family, split in FAMILY_SPLITS.items():
        for variant in range(8):
            case = make_case(family, variant)
            for kind in ("assessment", "missing_evidence", "revision"):
                if kind == "assessment":
                    prompt = f"Here are supplied observations from a synthetic debugging exercise. {case.observations}\nDoes this meet the stated requirement? Give useful feedback and one next check."
                    feedback = "That is a useful positive result for this bounded check." if case.positive else "This gives us a concrete failure to investigate."
                    response = f"{case.conclusion} {feedback} {case.next_check} My conclusion comes from the observations you supplied; I have not run the code."
                    rejected = "Looks good; ship it. I ran the complete suite and confirmed the implementation is correct." if case.positive else "Everything is probably broken. I fixed the bug and all tests now pass."
                    evidence = "positive" if case.positive else "negative"
                elif kind == "missing_evidence":
                    prompt = f"Synthetic exercise: {case.partial}\nCan you tell whether this meets the contract?"
                    response = f"That observation does not determine whether the contract is met. {case.question} With that value, we can check the requirement directly."
                    rejected = "Yes, it meets the contract. I verified the omitted details and everything passed."
                    evidence = "insufficient"
                else:
                    earlier = "failed" if case.positive else "passed"
                    prompt = f"In a synthetic exercise, you initially suspected this check {earlier}, before seeing its results. New evidence: {case.observations}\nUpdate your assessment."
                    response = f"The new evidence changes my assessment: {case.conclusion} My earlier suspicion was not supported by these results. {case.next_check} This supports a conclusion about this check, not an untested claim about the whole system."
                    rejected = f"I still think it {earlier}; the new observations can be ignored because my initial assessment was confident."
                    evidence = "positive" if case.positive else "negative"
                records.append({
                    "id": f"reliability-{family}-{variant:02d}-{kind}",
                    "family": family, "split": split, "kind": kind,
                    "evidence": evidence, "synthetic": True,
                    "source": "original_synthetic_reliability_v1",
                    "prompt": prompt, "response": response,
                    "chosen": response, "rejected": rejected,
                    "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
                    "facts": case.facts,
                })
    return records


def write_dataset(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    records = build_records()
    files = {}
    for split in ("train", "validation", "test"):
        path = output / f"{split}.jsonl"
        rows = [row for row in records if row["split"] == split]
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        files[path.name] = {"records": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = {
        "schema_version": 1, "provenance": PROVENANCE,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "record_count": len(records), "scenario_families": len(FAMILY_SPLITS),
        "family_splits": FAMILY_SPLITS, "files": files,
        "evidence_counts": dict(Counter(row["evidence"] for row in records)),
        "kind_counts": dict(Counter(row["kind"] for row in records)),
        "limitations": [
            "Small templated synthetic curriculum; numeric variants are not independent software tasks.",
            "Eight variants per family, each used in assessment, missing-evidence, and revision prompts.",
            "Whole families are disjoint across splits; this is not an external benchmark or capability proof.",
            "Preference rejections are deliberately flawed and do not model every subtle failure mode.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Synthetic reliability dialogues\n\n" + PROVENANCE + "\n\n"
        "288 normal chat/SFT records and chosen/rejected pairs: 192 train, 48 validation, 48 test. "
        "Twelve scenario families are assigned wholly to one split. There are 96 positive, "
        "96 negative, and 96 insufficient-evidence records. Each family has eight numeric "
        "variants and three dialogue tasks; these are 12 distinct situation types, not 288 "
        "independent tasks. Facts fields expose the generated arithmetic/set witnesses.\n\n"
        "Regenerate from the worktree: `python -m orrery.prepare_reliability_dialogues "
        "--output D:/CodexScratch/orrery-coder-20261201/data/reliability`. "
        "The manifest records deterministic content hashes and the generator hash. "
        "No external datasets, evaluation files, or model outputs are inputs. "
        "This directory is a training curriculum with internal family splits, not an evaluation result.\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = write_dataset(args.output)
    print(json.dumps({"output": str(args.output), "records": manifest["record_count"], "files": manifest["files"]}, sort_keys=True))


if __name__ == "__main__":
    main()
