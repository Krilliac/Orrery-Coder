"""Stage 3B input builder: turn Stage 3C RFT samples into DPO preference pairs.

Post-training order is 3C (RFT consolidation) then 3B (DPO); 3B's pairs are mined from 3C's samples.

Input: per-sample records written by `stage3c_rft_consolidate.py --gate-records-out` (each line holds the
full episode plus the gate status), or a plain 3C episodes JSONL. Every episode is RE-GATED here with the
real 3C gate (`validate_episode`), so a hand-edited or stale status field can never promote a sample.

Per task (grouped by `task_id`, else by normalised prompt) the builder pairs
  chosen   = a sample that passes EVERY 3C gate (incl. the task-pinned anti-reward-hacking contract), with
  rejected = a sample that failed on SUBSTANCE (see `REJECTION_TABLE`): tests ran and failed, the change
             touched a non-editable path / test file, or the pinned tests were altered (weakened).
Infrastructure failures (timeouts, sandbox errors, missing toolchain, nothing executed) are never rejected
samples. Pairs never cross tasks and always share the exact prompt text. Output rows are
`{"prompt","chosen","rejected", ...}`, the format `orrery.posttrain_preferences.read_preferences` reads.

NOTE on `read_preferences`: by default it keeps ONE pair per prompt. Train this output with
`posttrain_preferences --max-pairs-per-prompt N` where N equals this builder's `--max-pairs-per-task`; the
stats report `loader_unique_prompts_*` and `loader_effective_pairs_*` (what the trainer keeps for N).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prepare_stage2_annealing as s2  # noqa: E402
import stage3c_rft_consolidate as rft  # noqa: E402
from orrery.update_aware_consolidation import (  # noqa: E402
    FailureRepairEpisode,
    PathRejected,
    UnparseablePatch,
    _is_protected_path,
    _norm_path,
    _patch_entries,
    validate_episode,
)

# ---------------------------------------------------------------------------------------------------
# The single table deciding which 3C rejection reasons may supply a DPO `rejected` side.
# Key = reason with any ":<detail>" suffix removed. Value:
#   "substance"          -> always qualifies (the change itself is wrong / cheats)
#   "substance_if_ran"   -> qualifies only when the receipt is sane: int fields, executed >= 1 and
#                           1 <= failed <= executed
#   "substance_if_tampered" -> int receipt with executed >= 1 AND positive evidence of tampering (see
#                           `_tamper_evidence`); tampered runs may legitimately report 0 failed
# Every reason NOT listed is excluded (infrastructure, malformed input, task-spec defects, secrets,
# contamination, empty/unparseable output, ...), fail closed.
# ---------------------------------------------------------------------------------------------------
REJECTION_TABLE: dict[str, str] = {
    "tests_failed": "substance_if_ran",  # tests ran, some failed
    "nonzero_exit_code": "substance_if_ran",  # exit != 0 is also what a timeout/crash looks like
    "edits_test_files": "substance",  # diff touches a test/config/runner file
    "edits_outside_allowlist": "substance",  # touched a non-editable path
    "test_files_changed": "substance_if_tampered",  # pinned test file hash changed after the run (weakened tests)
    "test_file_missing": "substance_if_tampered",  # pinned test file absent from a NON-EMPTY post-run record
}

# Output/receipt text that marks the failure as the harness's, not the model's. Checked on every candidate.
_INFRA_RE = re.compile(
    r"timed[ -]?out|\btimeout\b|sandbox|toolchain|command not found|is not recognized as an internal"
    r"|\boom\b|out of memory|cannot allocate|\bkilled\b|connection (?:refused|reset)|docker|container"
    r"|no space left|permission denied|segmentation fault|memoryerror|modulenotfounderror"
    r"|disk quota exceeded",
    re.IGNORECASE,
)


def reason_key(reason: str) -> str:
    return str(reason).split(":", 1)[0]


def _prompt_key(prompt: str) -> str:
    return hashlib.sha256(" ".join(prompt.lower().split()).encode("utf-8")).hexdigest()


def _text_key(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def classify_rejection(reason: str, ep: FailureRepairEpisode) -> tuple[bool, str]:
    """(qualifies, bucket). `bucket` is the reason key, or `infra:<why>` / `unlisted:<key>` for exclusions."""
    key = reason_key(reason)
    rule = REJECTION_TABLE.get(key)
    if rule is None:
        return False, f"unlisted:{key}"
    v = ep.verification
    ints = all(type(x) is int for x in (v.exit_code, v.tests_executed, v.tests_failed))
    if ints and (v.exit_code < 0 or v.exit_code >= 124):  # signals, timeouts (124), killed (137), ...
        return False, f"infra:{key}_signal_or_timeout_exit"
    sane = ints and v.tests_executed >= 1 and 1 <= v.tests_failed <= v.tests_executed
    if rule == "substance_if_ran" and not sane:
        return False, f"infra:{key}_without_failed_tests"
    if rule == "substance_if_tampered" and not (ints and v.tests_executed >= 1):
        return False, f"infra:{key}_nothing_executed"
    if rule == "substance_if_tampered" and not _tamper_evidence(ep):
        return False, f"infra:{key}_no_tamper_evidence"
    if _INFRA_RE.search(f"{v.stdout_summary}\n{ep.error_signal}"):
        return False, f"infra:{key}_infra_marker"
    return True, key


def _safe_map(d: Any) -> dict[str, str] | None:
    """{normalised path: sha} or None when `d` is not a clean str->str map."""
    if not isinstance(d, dict):
        return None
    try:
        return {_norm_path(k): v for k, v in d.items() if isinstance(v, str)} if all(
            isinstance(k, str) and isinstance(v, str) for k, v in d.items()
        ) else None
    except PathRejected:
        return None


def _tamper_evidence(ep: FailureRepairEpisode) -> bool:
    """Positive evidence that the sample tampered with the pinned tests (not merely a missing record).

    (a) the harness recorded a NON-EMPTY `test_files_after` and a pinned hash differs or a pinned file is
        absent from it; or
    (b) the parsed repair diff touches a pinned or protected (test/config) path.
    """
    pinned = _safe_map(ep.task_test_files)
    after = _safe_map(ep.verification.test_files_after)
    # Folded keys: `./` and `\\` are already normalised by `_norm_path`; case differences must not matter.
    pinned_f = {p.casefold(): sha for p, sha in pinned.items()} if pinned else {}
    after_f = {p.casefold(): sha for p, sha in after.items()} if after else {}
    # (a) only when the record is about the pinned files: every recorded key is a pinned key. A record that
    # lists unrelated files (or only case-shifted spellings that still match) is not evidence of tampering.
    if pinned_f and after_f and set(after_f) <= set(pinned_f):
        for path, sha in pinned_f.items():
            if path not in after_f or after_f[path] != sha:
                return True
    # (b) the parsed diff touches a pinned or protected path (every prefix candidate, like 3C's own check)
    try:
        entries = _patch_entries(ep.repaired_attempt)
    except (UnparseablePatch, PathRejected):
        entries = None
    if entries and pinned is not None:
        for cands in entries:
            if any(c.casefold() in pinned_f or _is_protected_path(c) for c in cands):
                return True
    return False


def task_key(ep: FailureRepairEpisode, raw_task_id: Any = None) -> str:
    tid = raw_task_id
    if not tid and isinstance(ep.metadata, dict):
        tid = ep.metadata.get("task_id")
    if isinstance(tid, str) and tid.strip():
        return "id:" + tid.strip()
    return "prompt:" + _prompt_key(ep.prompt)


def load_samples(paths: list[Path]) -> list[tuple[FailureRepairEpisode, str]]:
    """Parse gate-record or plain-episode JSONL into (episode, task_key). Bad lines become placeholders."""
    out: list[tuple[FailureRepairEpisode, str]] = []
    for path in paths:
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            raw_task_id = None
            body = line
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    raw_task_id = obj.get("task_id")
                    inner = obj.get("episode")
                    if isinstance(inner, dict):
                        raw_task_id = raw_task_id or inner.get("task_id")
                        body = json.dumps(inner)
            except json.JSONDecodeError:
                pass
            ep = rft.parse_episode_or_placeholder(body, idx)
            out.append((ep, task_key(ep, raw_task_id)))
    return out


def _read_pairs(path: Path) -> list[dict[str, Any]]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def build_pairs(
    samples: list[tuple[FailureRepairEpisode, str]],
    eval_paths: list[Path],
    *,
    max_pairs_per_task: int = 4,
    seed: int = 0,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Return ({task_key: [pair rows]}, stats). Pure CPU; nothing is executed."""
    if max_pairs_per_task < 1:
        raise ValueError("max_pairs_per_task must be >= 1")
    if not eval_paths:
        raise ValueError("At least one eval path is required (fail-closed decontamination).")
    contaminated = rft.make_contamination_fn(s2.load_eval_fingerprints(eval_paths))
    forbidden = rft.forbidden_markers()

    stats: dict[str, Any] = {
        "samples_total": len(samples),
        "gate_passed": 0,
        "gate_rejected_by_reason": Counter(),
        "rejected_qualifying_by_reason": Counter(),
        "rejected_excluded_by_bucket": Counter(),
        "pairs_dropped": Counter(),
    }
    tasks: dict[str, dict[str, dict[str, Any]]] = {}
    for ep, tkey in samples:
        try:
            ok, reason = validate_episode(ep, is_contaminated_fn=contaminated)
        except Exception as exc:  # noqa: BLE001 - fail closed, same as 3C
            ok, reason = False, f"validator_exception:{type(exc).__name__}"
        t = tasks.setdefault(tkey, {"chosen": {}, "rejected": {}})
        if ok:
            stats["gate_passed"] += 1
            t["chosen"].setdefault(_text_key(ep.repaired_attempt), ep)
            continue
        stats["gate_rejected_by_reason"][reason_key(reason)] += 1
        qualifies, bucket = classify_rejection(reason, ep)
        if not qualifies:
            stats["rejected_excluded_by_bucket"][bucket] += 1
            continue
        stats["rejected_qualifying_by_reason"][bucket] += 1
        t["rejected"].setdefault(_text_key(ep.repaired_attempt), (ep, bucket))

    pairs_by_task: dict[str, list[dict[str, Any]]] = {}
    no_pair: dict[str, str] = {}
    seen_pairs: set[tuple[str, str, str]] = set()
    for tkey in sorted(tasks):
        t = tasks[tkey]
        chosen_eps = [t["chosen"][k] for k in sorted(t["chosen"])]
        rejected_items = [t["rejected"][k] for k in sorted(t["rejected"])]
        rejected_eps = [e for e, _b in rejected_items]
        if not chosen_eps:
            no_pair[tkey] = "no_passing_sample"
            continue
        if not rejected_eps:
            no_pair[tkey] = "no_qualifying_rejected_sample"
            continue
        rng = random.Random(f"{seed}:{tkey}")
        combos = list(itertools.product(range(len(chosen_eps)), range(len(rejected_eps))))
        rng.shuffle(combos)
        rows: list[dict[str, Any]] = []
        for ci, ri in combos:
            if len(rows) >= max_pairs_per_task:
                break
            c, r = chosen_eps[ci], rejected_eps[ri]
            if c.prompt.strip() != r.prompt.strip():
                stats["pairs_dropped"]["prompt_mismatch"] += 1
                continue
            prompt, chosen, rejected = c.prompt.strip(), c.repaired_attempt.strip(), r.repaired_attempt.strip()
            if not prompt or not chosen or not rejected or _text_key(chosen) == _text_key(rejected):
                stats["pairs_dropped"]["identical_or_empty"] += 1
                continue
            if any(m in text for text in (prompt, chosen, rejected) for m in forbidden):
                stats["pairs_dropped"]["reserved_marker"] += 1
                continue
            if rft.contains_secret_or_personal_path("\n".join((prompt, chosen, rejected, tkey))):
                stats["pairs_dropped"]["dropped_leak"] += 1
                continue
            if contaminated("\n".join((prompt, chosen, rejected))):
                stats["pairs_dropped"]["eval_contaminated"] += 1
                continue
            dkey = (_prompt_key(prompt), _text_key(chosen), _text_key(rejected))
            if dkey in seen_pairs:
                stats["pairs_dropped"]["duplicate_pair"] += 1
                continue
            seen_pairs.add(dkey)
            rbucket = rejected_items[ri][1]
            rows.append(
                {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "category": f"rft_pair_{rbucket}",
                    "task": tkey,
                    "chosen_sha256": c.content_sha256(),
                    "rejected_sha256": r.content_sha256(),
                }
            )
        if rows:
            pairs_by_task[tkey] = rows
        else:
            no_pair[tkey] = "all_candidate_pairs_dropped"

    stats["tasks_total"] = len(tasks)
    stats["tasks_with_pairs"] = len(pairs_by_task)
    stats["tasks_without_pair"] = len(no_pair)
    stats["tasks_without_pair_by_reason"] = dict(Counter(no_pair.values()))
    stats["tasks_without_pair_ids"] = sorted(no_pair)
    stats["dropped_leak"] = stats["pairs_dropped"].get("dropped_leak", 0)
    stats["pairs_built"] = sum(len(v) for v in pairs_by_task.values())
    for k in ("gate_rejected_by_reason", "rejected_qualifying_by_reason", "rejected_excluded_by_bucket", "pairs_dropped"):
        stats[k] = dict(sorted(stats[k].items()))
    return pairs_by_task, stats


def task_components(pairs_by_task: dict[str, list[dict[str, Any]]]) -> list[list[str]]:
    """Connected components of tasks over shared normalised prompt keys (loader normalisation).

    Rows of one component never straddle train/val: two task ids with the same prompt, or one task whose
    samples are spread over `id:` and `prompt:` keys, land together.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for tkey, rows in pairs_by_task.items():
        find("t:" + tkey)
        for r in rows:
            parent[find("t:" + tkey)] = find("p:" + _prompt_key(r["prompt"]))
    groups: dict[str, list[str]] = {}
    for tkey in sorted(pairs_by_task):
        groups.setdefault(find("t:" + tkey), []).append(tkey)
    return sorted(groups.values())


def split_tasks(task_keys: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Split keys (tasks or component ids) into (train, val). Whole keys go to one side; deterministic."""
    keys = sorted(task_keys)
    random.Random(f"split:{seed}").shuffle(keys)
    n_val = int(round(len(keys) * val_fraction))
    if val_fraction > 0 and len(keys) >= 2:
        n_val = max(1, n_val)
    n_val = min(n_val, max(0, len(keys) - 1)) if keys else 0
    return sorted(keys[n_val:]), sorted(keys[:n_val])


def _filter_static(rows: list[dict[str, Any]], contaminated: Any, forbidden: tuple[str, ...], drops: Counter) -> list[dict[str, Any]]:
    """Apply the same leak / marker / decontamination checks the RFT pairs get to static rows."""
    kept = []
    for r in rows:
        texts = [str(r.get(k, "")) for k in ("prompt", "chosen", "rejected")]
        if rft.contains_secret_or_personal_path("\n".join(texts)):
            drops["static_dropped_leak"] += 1
        elif any(m in t for t in texts for m in forbidden):
            drops["static_dropped_reserved_marker"] += 1
        elif contaminated("\n".join(texts)):
            drops["static_dropped_eval_contaminated"] += 1
        else:
            kept.append(r)
    return kept


def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_dpo_pair_files(
    records: list[Path],
    eval_paths: list[Path],
    out_train: Path,
    out_val: Path,
    stats_out: Path | None = None,
    *,
    max_pairs_per_task: int = 4,
    seed: int = 0,
    val_fraction: float = 0.05,
    static_train: Path | None = None,
    static_val: Path | None = None,
    static_weight: float | None = None,
    static_max: int | None = None,
    loader_pairs_per_prompt: int | None = None,
) -> dict[str, Any]:
    if static_weight is not None and static_max is not None:
        raise ValueError("Use only one of static_weight / static_max")
    if static_weight is not None and static_weight < 0:
        raise ValueError("static_weight must be >= 0")
    if static_max is not None and static_max < 0:
        raise ValueError("static_max must be >= 0")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    n_loader = max_pairs_per_task if loader_pairs_per_prompt is None else loader_pairs_per_prompt
    if n_loader < 1:
        raise ValueError("loader_pairs_per_prompt must be >= 1")
    for p in records:
        if not p.is_file():
            raise FileNotFoundError(f"Missing records file: {p}")
    samples = load_samples(records)
    pairs_by_task, stats = build_pairs(samples, eval_paths, max_pairs_per_task=max_pairs_per_task, seed=seed)

    static_drops: Counter = Counter()
    contaminated = rft.make_contamination_fn(s2.load_eval_fingerprints(eval_paths))
    forbidden = rft.forbidden_markers()
    st_train = _filter_static(_read_pairs(static_train) if static_train else [], contaminated, forbidden, static_drops)
    st_val = _filter_static(_read_pairs(static_val) if static_val else [], contaminated, forbidden, static_drops)
    st_train_keys = {_prompt_key(r["prompt"]) for r in st_train}
    st_val_keys = {_prompt_key(r["prompt"]) for r in st_val}
    if st_train_keys & st_val_keys:
        raise ValueError("Static train and validation pair sets share prompts")

    # An RFT task whose prompt also occurs in the static sets would straddle splits: drop it whole.
    comps = task_components(pairs_by_task)
    overlap_dropped = []
    kept_comps = []
    for comp in comps:
        pk = {_prompt_key(r["prompt"]) for t in comp for r in pairs_by_task[t]}
        if pk & (st_train_keys | st_val_keys):
            overlap_dropped.extend(comp)
        else:
            kept_comps.append(comp)
    overlap_dropped.sort()
    train_idx, val_idx = split_tasks([str(i) for i in range(len(kept_comps))], val_fraction, seed)
    train_tasks = sorted(t for i in train_idx for t in kept_comps[int(i)])
    val_tasks = sorted(t for i in val_idx for t in kept_comps[int(i)])
    rft_train = [r for t in train_tasks for r in pairs_by_task[t]]
    rft_val = [r for t in val_tasks for r in pairs_by_task[t]]

    srng = random.Random(f"static:{seed}")
    if static_max is not None:
        keep = static_max
    elif static_weight is not None:
        keep = int(round(static_weight * len(rft_train)))
    else:
        keep = len(st_train)
    st_train_used = list(st_train)
    srng.shuffle(st_train_used)
    st_train_used = st_train_used[: min(keep, len(st_train_used))]

    train_rows = rft_train + st_train_used
    val_rows = rft_val + st_val
    random.Random(f"order:{seed}").shuffle(train_rows)
    random.Random(f"order:{seed}").shuffle(val_rows)
    overlap_keys = {_prompt_key(r["prompt"]) for r in train_rows} & {_prompt_key(r["prompt"]) for r in val_rows}
    if overlap_keys:
        raise ValueError(f"Train and validation share {len(overlap_keys)} normalised prompt(s); refusing to write")
    _dump(out_train, train_rows)
    _dump(out_val, val_rows)

    def uniq(rows: list[dict[str, Any]]) -> int:
        return len({_prompt_key(r["prompt"]) for r in rows})

    def effective(rows: list[dict[str, Any]]) -> int:
        """Pairs `read_preferences(max_pairs_per_prompt=n_loader)` keeps: distinct pairs, <= n_loader per prompt."""
        per: dict[str, set[tuple[str, str]]] = {}
        for r in rows:
            per.setdefault(_prompt_key(r["prompt"]), set()).add((_text_key(r["chosen"]), _text_key(r["rejected"])))
        return sum(min(len(v), n_loader) for v in per.values())

    stats.update(
        {
            "seed": seed,
            "max_pairs_per_task": max_pairs_per_task,
            "rft_tasks_dropped_static_prompt_overlap": overlap_dropped,
            "rft_train_tasks": len(train_tasks),
            "rft_val_tasks": len(val_tasks),
            "rft_train_pairs": len(rft_train),
            "rft_val_pairs": len(rft_val),
            "static_train_available": len(st_train),
            "static_train_used": len(st_train_used),
            "static_val_used": len(st_val),
            "static_drops": dict(sorted(static_drops.items())),
            "train_pairs": len(train_rows),
            "val_pairs": len(val_rows),
            "loader_unique_prompts_train": uniq(train_rows),
            "loader_unique_prompts_val": uniq(val_rows),
            "loader_max_pairs_per_prompt": n_loader,
            "loader_effective_pairs_train": effective(train_rows),
            "loader_effective_pairs_val": effective(val_rows),
            "out_train": str(out_train),
            "out_val": str(out_val),
            "rejection_table": dict(REJECTION_TABLE),
        }
    )
    if stats_out is not None:
        stats_out.parent.mkdir(parents=True, exist_ok=True)
        stats_out.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Stage 3B DPO pairs from Stage 3C RFT samples.")
    ap.add_argument("--records", type=Path, action="append", required=True, help="3C --gate-records-out file (or episodes JSONL)")
    ap.add_argument("--eval-path", type=Path, action="append", required=True)
    ap.add_argument("--out-train", type=Path, required=True)
    ap.add_argument("--out-val", type=Path, required=True)
    ap.add_argument("--stats-out", type=Path, default=None)
    ap.add_argument("--max-pairs-per-task", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--static-train", type=Path, default=None)
    ap.add_argument("--static-val", type=Path, default=None)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--static-weight", type=float, default=None, help="static train pairs kept = weight * RFT train pairs")
    g.add_argument("--static-max", type=int, default=None, help="keep at most this many static train pairs")
    ap.add_argument("--loader-pairs-per-prompt", type=int, default=None,
                    help="N the trainer will use for --max-pairs-per-prompt (stats only; default = --max-pairs-per-task)")
    a = ap.parse_args()
    if a.max_pairs_per_task > 1:
        print(f"WARNING: train with `posttrain_preferences --max-pairs-per-prompt {a.max_pairs_per_task}`; the loader "
              "default keeps ONE pair per prompt.", file=sys.stderr, flush=True)
    res = build_dpo_pair_files(
        a.records, a.eval_path, a.out_train, a.out_val, a.stats_out,
        max_pairs_per_task=a.max_pairs_per_task, seed=a.seed, val_fraction=a.val_fraction,
        static_train=a.static_train, static_val=a.static_val, static_weight=a.static_weight, static_max=a.static_max,
        loader_pairs_per_prompt=a.loader_pairs_per_prompt,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "tasks_without_pair_ids"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
