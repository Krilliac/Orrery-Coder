"""Calibrate the unfenced-code detector of ``prose_quality`` on locally sampled rows (lane C2).

  python code_detect_calibration.py SAMPLES_DIR OUT_DIR [--per-source 20] [--seed 7] [--config PATH]
                                   [--against OLD_PROSE_QUALITY_PY]

SAMPLES_DIR holds ``*.sample.jsonl`` files written by ``stream_cli.py sample`` (one JSON document per line with
``text`` and ``family``). A row in which the detector finds no code gets the same verdict either way (nothing else
differs), so only rows with detected code are evaluated, twice with the same config: once with code detection on
(the config as given) and once with ``indented_code`` and ``code_runs`` switched off in every family, which is the
behaviour before lane C2. It prints, per sample file, the rows read, the rows with detected code, their keep counts
in both runs, the verdict changes in each direction and the reasons of the changed rows, and writes
``OUT_DIR/<sample>.changed.txt``: up to ``--per-source`` randomly chosen changed rows (seeded), each with its row
index, both verdicts, the detected code share and at most two lines of the largest detected code span, for hand
labelling. Nothing is uploaded and no network is used; the sample text never leaves OUT_DIR.

``--against`` compares with an earlier version of the detector instead of detection off (lane C3: the a0668ef
module): the given ``prose_quality.py`` is loaded under its own module name with the ``config/prose_quality.json``
next to it, a row is evaluated when its removed spans differ between the two versions (identical spans give identical
verdicts), and the excerpt shows the lines that only the current version removes. The columns then read "keep_old"
and "keep_new" in place of "keep_off" and "keep_on".

Families without code detection (web_rule, books_pd) are skipped. Never modifies its inputs. Single-threaded,
memory O(largest row).
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v5 import prose_quality as pq  # noqa: E402


def detection_off(cfg: pq.ProseConfig) -> pq.ProseConfig:
    """The same config with indented-block and code-run detection off in the base and every family."""
    raw = copy.deepcopy(dict(cfg.raw))
    for prof in [raw["base"], *raw["families"].values()]:
        ex = prof.get("exempt")
        if isinstance(ex, dict):
            for k in ("indented_code", "code_runs"):
                if k in ex:
                    ex[k] = False
    return pq.ProseConfig(raw)


def load_old_module(path: Path) -> Any:
    """An earlier ``prose_quality.py`` loaded under the module name ``prose_quality_old`` (stdlib-only module)."""
    spec = importlib.util.spec_from_file_location("prose_quality_old", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["prose_quality_old"] = mod  # dataclasses resolve the module by name while the class is built
    spec.loader.exec_module(mod)
    return mod


def new_code_excerpt(text: str, ex: dict[str, Any], old: Any, old_ex: dict[str, Any], max_lines: int = 2,
                     max_chars: int = 160) -> list[str]:
    """At most ``max_lines`` lines that the current detector removes and the old one does not."""
    cur = pq.split_exempt(text, {**ex, "indented_code": False, "code_runs": False}).prose
    lines = cur.split("\n")
    new = {k for a, b in pq._code_spans(lines, ex) for k in range(a, b + 1)}
    was = {k for a, b in old._code_spans(lines, old_ex) for k in range(a, b + 1)}
    return [lines[k].rstrip()[:max_chars] for k in sorted(new - was) if lines[k].strip()][:max_lines]


def largest_code_excerpt(text: str, ex: dict[str, Any], max_lines: int = 2, max_chars: int = 160) -> list[str]:
    """At most ``max_lines`` lines (each cut to ``max_chars``) from the largest detected code span."""
    cur = pq.split_exempt(text, {**ex, "indented_code": False, "code_runs": False}).prose  # fences and <pre> gone
    lines = cur.split("\n")
    spans = pq._code_spans(lines, ex)
    if not spans:
        return []
    a, b = max(spans, key=lambda ab: sum(len(lines[k]) for k in range(ab[0], ab[1] + 1)))
    out = [ln.rstrip()[:max_chars] for ln in lines[a:b + 1] if ln.strip()]
    return out[:max_lines]


def run(samples: Path, out_dir: Path, per_source: int, seed: int, config: Optional[Path],
        against: Optional[Path] = None) -> int:
    cfg_on = pq.ProseConfig.load(config)
    old = load_old_module(against) if against is not None else None
    if against is None:
        cfg_off = detection_off(cfg_on)
    else:
        cfg_off = old.ProseConfig.load(against.parent / "config" / "prose_quality.json")
    ev_off = pq.evaluate_document if old is None else old.evaluate_document
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(samples.glob("*.sample.jsonl"))
    if not files:
        print(f"no *.sample.jsonl in {samples}", file=sys.stderr)
        return 2
    a_name, b_name = ("off", "on") if old is None else ("old", "new")
    print(f"source\tfamily\trows\trows_with_code\tcode_rows_keep_{a_name}\tcode_rows_keep_{b_name}\tkeep_to_drop"
          "\tdrop_to_keep\tchanged_frac")
    for f in files:
        rows = 0
        keep_off = keep_on = k2d = d2k = with_code = 0
        fam_seen: Counter = Counter()
        reasons: Counter = Counter()
        changed: list[tuple[int, str, str, float, list[str]]] = []
        with open(f, encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                doc = json.loads(line)
                fam = doc.get("family")
                text = doc.get("text") or ""
                if fam not in cfg_on.families() or not cfg_on.profile(fam)["exempt"].get("code_runs") and not \
                        cfg_on.profile(fam)["exempt"].get("indented_code"):
                    continue
                fam_seen[fam] += 1
                rows += 1
                ex_on = cfg_on.profile(fam)["exempt"]
                if old is None:
                    if not pq.split_exempt(text, ex_on).code_chars:
                        continue  # no detected code: the verdict cannot change
                elif tuple(pq.split_exempt(text, ex_on)) == tuple(
                        old.split_exempt(text, cfg_off.profile(fam)["exempt"])):
                    continue  # the same removed spans: the verdict cannot change
                a = ev_off(text, fam, cfg_off)
                b = pq.evaluate_document(text, fam, cfg_on)
                keep_off += a.keep
                keep_on += b.keep
                code = b.stats.get("code_chars", 0)
                with_code += code > 0
                if a.keep != b.keep:
                    if a.keep:
                        k2d += 1
                        reasons[f"drop:{b.reason}"] += 1
                    else:
                        d2k += 1
                        reasons[f"keep_was:{a.reason}"] += 1
                    share = code / max(1, len(text))
                    excerpt = (largest_code_excerpt(text, ex_on) if old is None
                               else new_code_excerpt(text, ex_on, old, cfg_off.profile(fam)["exempt"]))
                    changed.append((idx, a.reason, b.reason, share, excerpt))
        fam = ",".join(sorted(fam_seen)) or "-"
        n_changed = k2d + d2k
        print(f"{f.name.replace('.sample.jsonl', '')}\t{fam}\t{rows}\t{with_code}\t{keep_off}\t{keep_on}\t{k2d}\t"
              f"{d2k}\t{(n_changed / rows if rows else 0):.4f}", flush=True)
        if reasons:
            print("    reasons: " + ", ".join(f"{k}={v}" for k, v in reasons.most_common()))
        rng = random.Random(seed)
        pick = sorted(rng.sample(changed, min(per_source, len(changed))))
        with open(out_dir / f"{f.name.replace('.sample.jsonl', '')}.changed.txt", "w", encoding="utf-8",
                  newline="\n") as oh:
            oh.write(f"# {f.name}: {n_changed} changed of {rows}; {len(pick)} shown\n")
            for idx, ra, rb, share, ex_lines in pick:
                oh.write(f"row {idx}\toff={ra}\ton={rb}\tcode_share={share:.3f}\tlabel=\n")
                for ln in ex_lines:
                    oh.write(f"    | {ln}\n")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("samples", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--per-source", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--against", type=Path, default=None, help="an earlier prose_quality.py to compare with")
    a = ap.parse_args(argv)
    return run(a.samples, a.out_dir, a.per_source, a.seed, a.config, a.against)


if __name__ == "__main__":
    raise SystemExit(main())
