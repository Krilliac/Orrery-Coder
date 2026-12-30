"""Average N Hugging Face format checkpoints (``model.safetensors`` + ``config.json``) into one.

Weight averaging of checkpoints from the stable phase of a WSD run (the same trajectory, a few hundred steps
apart) is a free-gain candidate before the decay; this is the tool that builds the averaged weights.

* ``--mode uniform``: every input weighs ``1/N``.
* ``--mode ema --ema-decay d``: the inputs are given oldest first and weigh ``d ** (N - 1 - i)``, normalised to sum
  to 1 (the newest one weighs most). ``--weights`` gives explicit weights instead (normalised).
* ``--mode extra-merge --extrapolate-alpha alpha``: rank-1 trajectory extrapolation (arXiv:2605.26484), computing
  ``W_late + alpha * (W_late - W_early)`` across early window ``k = N // 2`` and late window ``N - k``.
* The average is built one tensor at a time in float64 from memory mapped inputs. The whole averaged model (in the
  input dtype) is held in RAM until ``save_file`` writes it, plus the temporaries of the tensor being averaged (about
  two float64 copies of the largest tensor). The output keeps each tensor's input
  dtype; non floating tensors must be identical in every input and are copied.
* It refuses inputs whose ``config.json``, ``tokenizer.json`` (and ``tokenizer_config.json``), tensor names, shapes
  or dtypes differ, and non finite results.
* It writes ``model.safetensors`` and ``config.json`` (and the tokenizer files / ``generation_config.json`` from the
  last input directory ``dirs[-1]`` when present, plus canonical repo-owned ``REMOTE_CODE_FILES`` and scrubbed JSON
  metadata) plus ``average_receipt.json``: inputs, their sha256, the weights, the output sha256.

Usage::

    python -m orrery.average_checkpoints --inputs A B C --out OUT_DIR [--mode uniform | --mode ema --ema-decay 0.7]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import secrets
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from orrery.release_hygiene import audit_release_json, copy_remote_code, scrub_release_files

WEIGHTS_NAME = "model.safetensors"
RECEIPT_NAME = "average_receipt.json"
SIDE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "tokenizer_build.json",
)
MATCHED_FILES = ("tokenizer.json",)
_BENIGN_CONFIG_KEYS = frozenset({"transformers_version"})


class AverageError(ValueError):
    """The inputs cannot be averaged (mismatch, bad weights, non finite result)."""


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def resolve_weights_file(spec: str | Path) -> tuple[Path, Path]:
    """``(directory, safetensors file)`` for a checkpoint directory or a ``*.safetensors`` path."""
    p = Path(spec)
    if p.is_dir():
        f = p / WEIGHTS_NAME
    else:
        f, p = p, p.parent
    if not f.is_file():
        raise AverageError(f"no safetensors weights at {f}")
    return p, f


def _canonicalize_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize benign HF transformers version metadata differences while keeping every architectural key strict."""
    out = {k: v for k, v in cfg.items() if k not in _BENIGN_CONFIG_KEYS}
    if "torch_dtype" in out and "dtype" not in out:
        out["dtype"] = out.pop("torch_dtype")
    else:
        out.pop("torch_dtype", None)
    out.setdefault("tie_word_embeddings", True)
    return out


def _read_milestone_tokens(dirs: Sequence[Path]) -> list[float] | None:
    vals: list[float] = []
    for d in dirs:
        mp = d / "milestone.json"
        if not mp.is_file():
            return None
        try:
            data = _read_json(mp)
        except Exception:
            return None
        tok = None
        for key in ("committed_tokens", "global_tokens_seen", "tokens_seen"):
            val = data.get(key)
            if val is not None:
                tok = val
                break
        try:
            numeric = float(tok)
        except (TypeError, ValueError, OverflowError):
            return None
        if tok is None or not math.isfinite(numeric):
            return None
        vals.append(numeric)
    if len(vals) == len(dirs) and all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)):
        return vals
    return None


def _wsm_weights(n: int, mode: str, tokens: Sequence[float] | None = None) -> list[float]:
    """Theorem 3.1 WSM (arXiv:2507.17634) weights over uniform or irregular token spacing.

    For schedule s(u) on u in [0, 1] with s(0) = 1, s(1) = 0:
      - ``wsm-linear``: s(u) = 1 - u (exact 1/n on uniform spacing; interval-proportional on irregular spacing)
      - ``wsm-1sqrt``:  s(u) = 1 - sqrt(u) (convex cooldown matching WSD 1-sqrt decay)
      - ``wsm-sqrt``:   s(u) = sqrt(1 - u) (concave decay favouring newer checkpoints)
      - ``wsm-cosine``: s(u) = 0.1 + 0.45 * (1 + cos(pi * u)) (exact WSM Theorem 3.1 weights for WSD cosine cooldown to 0.1x)
    Uses right-shifted normalized grid u_i in [0, (n-1)/n] so the final checkpoint always carries positive weight s(u_{n-1}).
    """
    if tokens is not None:
        if len(tokens) != n:
            raise AverageError(f"--tokens has {len(tokens)} values for {n} inputs")
        ts = [float(t) for t in tokens]
        if any(not math.isfinite(t) for t in ts) or any(ts[i] >= ts[i + 1] for i in range(n - 1)):
            raise AverageError(f"--tokens must be strictly increasing finite numbers: {ts}")
        span = ts[-1] - ts[0]
        # Scale so u_0 = 0 and u_{n-1} = (n - 1) / n (final slot keeps 1/n tail mass)
        scale = (span * n) / (n - 1)
        u = [(t - ts[0]) / scale for t in ts]
    else:
        u = [i / n for i in range(n)]

    if mode == "wsm-linear":
        sched = lambda x: 1.0 - x
    elif mode == "wsm-1sqrt":
        sched = lambda x: 1.0 - math.sqrt(max(0.0, min(1.0, x)))
    elif mode == "wsm-sqrt":
        sched = lambda x: math.sqrt(max(0.0, min(1.0, 1.0 - x)))
    elif mode == "wsm-cosine":
        sched = lambda x: 0.1 + 0.45 * (1.0 + math.cos(math.pi * max(0.0, min(1.0, x))))
    else:
        raise AverageError(f"unknown WSM mode {mode!r}")

    s = [sched(ui) for ui in u]
    # Theorem 3.1: c_0 = 1 - s(u_1), c_j = s(u_j) - s(u_{j+1}), c_{n-1} = s(u_{n-1})
    raw: list[float] = []
    for i in range(n):
        if i == 0:
            raw.append(max(0.0, 1.0 - s[1]))
        elif i < n - 1:
            raw.append(max(0.0, s[i] - s[i + 1]))
        else:
            raw.append(max(0.0, s[i]))
    return raw


def make_weights(
    n: int,
    mode: str,
    ema_decay: float | None,
    explicit: Sequence[float] | None,
    *,
    tokens: Sequence[float] | None = None,
    extrapolate_alpha: float = 0.25,
    allow_negative: bool = False,
) -> list[float]:
    """Normalised weights for ``n`` inputs listed oldest first."""
    if n < 2:
        raise AverageError(f"averaging needs at least 2 checkpoints, got {n}")
    if explicit is not None:
        raw = [float(w) for w in explicit]
        if len(raw) != n:
            raise AverageError(f"--weights has {len(raw)} values for {n} inputs")
    elif mode == "uniform":
        raw = [1.0] * n
    elif mode == "ema":
        if ema_decay is None or not (0.0 < ema_decay <= 1.0):
            raise AverageError("--mode ema needs --ema-decay in (0, 1]")
        raw = [ema_decay ** (n - 1 - i) for i in range(n)]
    elif mode in ("wsm-linear", "wsm-1sqrt", "wsm-sqrt", "wsm-cosine"):
        raw = _wsm_weights(n, mode, tokens=tokens)
    elif mode == "extra-merge":
        if (
            extrapolate_alpha is None
            or isinstance(extrapolate_alpha, bool)
            or not math.isfinite(float(extrapolate_alpha))
            or float(extrapolate_alpha) < 0.0
        ):
            raise AverageError(f"--extrapolate-alpha must be finite and >= 0, got {extrapolate_alpha!r}")
        alpha = float(extrapolate_alpha)
        k = n // 2
        late_n = n - k
        raw = [-alpha / k] * k + [(1.0 + alpha) / late_n] * late_n
    else:
        raise AverageError(f"unknown mode {mode!r}")
    if any(not math.isfinite(w) for w in raw):
        raise AverageError(f"weights must be finite, non negative and not all zero: {raw}")
    neg_ok = (explicit is None and mode == "extra-merge") or bool(allow_negative)
    if not neg_ok and any(w < 0 for w in raw):
        raise AverageError(f"weights must be finite, non negative and not all zero: {raw}")
    total = math.fsum(raw)
    if not math.isfinite(total) or total <= 0.0:
        if neg_ok:
            raise AverageError(f"weights sum must be finite and strictly positive, got {total}: {raw}")
        raise AverageError(f"weights must be finite, non negative and not all zero: {raw}")
    out = [w / total for w in raw]
    if not math.isclose(math.fsum(out), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise AverageError(f"normalised weights do not sum to 1.0: {out}")
    return out


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _tensor_table(path: Path) -> dict[str, tuple[tuple[int, ...], str]]:
    table: dict[str, tuple[tuple[int, ...], str]] = {}
    with safe_open(str(path), framework="pt", device="cpu", backend="pread") as fh:
        for key in fh.keys():
            sl = fh.get_slice(key)
            table[key] = (tuple(int(d) for d in sl.get_shape()), str(sl.get_dtype()))
    return table


def validate_inputs(dirs: Sequence[Path], files: Sequence[Path]) -> dict[str, tuple[tuple[int, ...], str]]:
    """Raise ``AverageError`` unless config, tokenizer and every tensor name/shape/dtype agree. Returns the table."""
    base_dir = dirs[0]
    cfg0 = base_dir / "config.json"
    if not cfg0.is_file():
        raise AverageError(f"no config.json next to {files[0]}")
    base_cfg = _canonicalize_config(_read_json(cfg0))
    for d in dirs[1:]:
        c = d / "config.json"
        if not c.is_file():
            raise AverageError(f"no config.json next to the weights in {d}")
        if _canonicalize_config(_read_json(c)) != base_cfg:
            raise AverageError(f"config.json differs: {cfg0} vs {c}")
    for name in MATCHED_FILES:
        digests = {str(d / name): sha256_file(d / name) if (d / name).is_file() else None for d in dirs}
        if len(set(digests.values())) != 1:
            raise AverageError(f"{name} differs or is missing in some inputs: {digests}")
    base_table = _tensor_table(files[0])
    for f in files[1:]:
        table = _tensor_table(f)
        if table.keys() != base_table.keys():
            only_a = sorted(set(base_table) - set(table))[:5]
            only_b = sorted(set(table) - set(base_table))[:5]
            raise AverageError(f"tensor names differ between {files[0]} and {f}: only first {only_a}, only second {only_b}")
        for key, spec in base_table.items():
            if table[key] != spec:
                raise AverageError(f"tensor {key!r} differs: {spec} in {files[0]} vs {table[key]} in {f}")
    return base_table


def _flush_stage(stage: Path) -> None:
    """Flush every staged artifact before a directory is published."""
    for artifact in stage.iterdir():
        if artifact.is_file():
            with artifact.open("r+b") as fh:
                os.fsync(fh.fileno())
    if os.name == "posix":
        fd = os.open(stage, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextlib.contextmanager
def _new_stage(parent: Path):
    """Create an exclusive sibling directory with a caller-readable Windows ACL."""
    staged = parent / f".orrery-average-{os.getpid()}-{secrets.token_hex(8)}"
    staged.mkdir(mode=0o700 if os.name == "posix" else 0o777)
    try:
        yield staged
    finally:
        if staged.exists():
            shutil.rmtree(staged)


def average_checkpoints(
    inputs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    mode: str = "uniform",
    ema_decay: float | None = None,
    weights: Sequence[float] | None = None,
    tokens: Sequence[float] | None = None,
    extrapolate_alpha: float = 0.25,
    allow_negative_weights: bool = False,
    allow_uniform_spacing: bool = False,
) -> dict[str, Any]:
    """Average ``inputs`` (oldest first) into ``out_dir``. Returns the receipt (also written to the directory)."""
    resolved = [resolve_weights_file(s) for s in inputs]
    dirs = [d for d, _ in resolved]
    files = [f for _, f in resolved]
    eff_tokens = list(tokens) if tokens is not None else (_read_milestone_tokens(dirs) if mode.startswith("wsm-") else None)
    if mode.startswith("wsm-") and weights is None and eff_tokens is None and not allow_uniform_spacing:
        raise AverageError("WSM requires valid increasing milestone tokens or --tokens; use --assume-uniform-spacing explicitly")
    w = make_weights(
        len(files),
        mode,
        ema_decay,
        weights,
        tokens=eff_tokens,
        extrapolate_alpha=extrapolate_alpha,
        allow_negative=allow_negative_weights,
    )
    table = validate_inputs(dirs, files)
    out = Path(out_dir)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output directory already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    averaged: dict[str, torch.Tensor] = {}
    with contextlib.ExitStack() as stack:
        handles = [stack.enter_context(safe_open(str(f), framework="pt", device="cpu", backend="pread")) for f in files]
        for key in sorted(table):
            first = handles[0].get_tensor(key)
            if not first.dtype.is_floating_point:
                for h, f in zip(handles[1:], files[1:], strict=True):
                    if not torch.equal(first, h.get_tensor(key)):
                        raise AverageError(f"non floating tensor {key!r} differs in {f}; it cannot be averaged")
                averaged[key] = first.clone()
                continue
            acc = first.to(torch.float64).mul_(w[0])
            for h, wi in zip(handles[1:], w[1:], strict=True):
                acc.add_(h.get_tensor(key).to(torch.float64), alpha=wi)
            if not bool(torch.isfinite(acc).all()):
                raise AverageError(f"tensor {key!r} has non finite values in the average")
            casted = acc.to(first.dtype).contiguous()
            if not bool(torch.isfinite(casted).all()):
                raise AverageError(
                    f"tensor {key!r} overflowed to non finite values after casting to {first.dtype}"
                )
            averaged[key] = casted
            del acc

    n_tensors = len(averaged)
    # Publish a complete generation in one directory rename. Refusing an existing destination avoids
    # pairing new weights with an old receipt or metadata after a partial update.
    with _new_stage(out.parent) as staged:
        weights_out = staged / WEIGHTS_NAME
        save_file(averaged, str(weights_out), metadata={"format": "pt"})
        del averaged
        src_meta_dir = dirs[-1]
        shutil.copyfile(src_meta_dir / "config.json", staged / "config.json")
        for name in SIDE_FILES:
            if (src_meta_dir / name).is_file():
                shutil.copyfile(src_meta_dir / name, staged / name)
        copy_remote_code(staged)
        scrub_release_files(staged)
        hygiene_problems = audit_release_json(staged)
        if hygiene_problems:
            raise AverageError(f"release hygiene audit failed on averaged checkpoint: {hygiene_problems}")

        receipt = {
            "schema": "orrery-checkpoint-average-v1",
            "mode": "explicit" if weights is not None else mode,
            "ema_decay": ema_decay if (weights is None and mode == "ema") else None,
            **({"extrapolate_alpha": float(extrapolate_alpha)} if (weights is None and mode == "extra-merge") else {}),
            "tokens": eff_tokens,
            "token_source": (
                "explicit" if tokens is not None else
                "milestone" if eff_tokens is not None else
                "uniform_assumption" if mode.startswith("wsm-") and weights is None else None
            ),
            "inputs": [
                {"path": str(f), "sha256": sha256_file(f), "weight": wi, "order": i}
                for i, (f, wi) in enumerate(zip(files, w, strict=True))
            ],
            "config_sha256": sha256_file(staged / "config.json"),
            "tensor_count": n_tensors,
            "output": {"path": str(out / WEIGHTS_NAME), "sha256": sha256_file(weights_out), "bytes": weights_out.stat().st_size},
            "accumulate_dtype": "float64",
        }
        (staged / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        _flush_stage(staged)
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Output directory appeared during averaging: {out}")
        os.rename(staged, out)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", nargs="+", required=True, help="checkpoint dirs (or .safetensors files), oldest first")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument(
        "--mode",
        choices=("uniform", "ema", "wsm-linear", "wsm-1sqrt", "wsm-sqrt", "wsm-cosine", "extra-merge"),
        default="uniform",
    )
    ap.add_argument("--ema-decay", type=float, default=None)
    ap.add_argument(
        "--extrapolate-alpha",
        type=float,
        default=0.25,
        help="rank-1 trajectory extrapolation step >= 0 for --mode extra-merge (default: 0.25)",
    )
    ap.add_argument("--weights", type=float, nargs="+", default=None, help="explicit weights (normalised)")
    ap.add_argument(
        "--allow-negative-weights",
        action="store_true",
        help="allow negative entries in explicit --weights (for custom trajectory extrapolation)",
    )
    ap.add_argument("--tokens", type=float, nargs="+", default=None, help="optional committed_tokens per input for WSM modes")
    ap.add_argument("--assume-uniform-spacing", action="store_true", help="allow WSM without valid milestone tokens")
    ns = ap.parse_args(argv)
    if ns.weights is not None and ns.mode == "ema" and ns.ema_decay is not None:
        print("REFUSED: --weights cannot be combined with --mode ema --ema-decay; give one or the other", file=sys.stderr)
        return 2
    if ns.weights is not None and ns.mode == "extra-merge":
        print(
            "REFUSED: --weights cannot be combined with --mode extra-merge; use --allow-negative-weights with explicit --weights",
            file=sys.stderr,
        )
        return 2
    out_resolved = Path(ns.out).resolve()
    for spec in ns.inputs:
        src = Path(spec)
        src_dir = src if src.is_dir() else src.parent
        if src_dir.resolve() == out_resolved:
            print(f"REFUSED: --out {ns.out} is the same folder as input {spec}; choose a new output folder", file=sys.stderr)
            return 2
    try:
        receipt = average_checkpoints(
            ns.inputs,
            ns.out,
            mode=ns.mode,
            ema_decay=ns.ema_decay,
            weights=ns.weights,
            allow_uniform_spacing=ns.assume_uniform_spacing,
            tokens=ns.tokens,
            extrapolate_alpha=ns.extrapolate_alpha,
            allow_negative_weights=ns.allow_negative_weights,
        )
    except AverageError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: receipt[k] for k in ("mode", "tensor_count", "output")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
