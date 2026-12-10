#!/usr/bin/env bash
# Quality baseline on a disposable Linux VM (docs/EVALUATION.md, "Running on a disposable Linux VM").
#
#   pack   (source machine: Linux, macOS or Git Bash on Windows) copy only what the run reads into one tarball:
#            EVALSETS=<public eval export>  ANCHOR=<anchor dir>  SCRATCH=<coder scratch tree>  WORK=<work root>
#            [TRAINING_MANIFEST=<shard manifest.json>]
#            orrery-zero/ops/quality_baseline_vm.sh pack <bundle.tar> <ckpt/hf> [<ckpt/hf> ...]
#          Copied: the eval registry's evalsets / scratch / work files (plus the export's manifest.json), the anchor's
#          two files, and per checkpoint config.json, model*.safetensors (+ index), tokenizer*, generation_config.json,
#          special_tokens_map.json, *.py and a sibling stage_receipt.json. Never a dotfile (.env, ...).
#   pack-parts <out dir> <ckpt/hf> ...   the same content split into common.tar and ckpt-<label>.tar (extract all into
#          one directory; TOKEN_HISTOGRAM=<token_histogram.npy> is added to common.tar when set)
#   setup  (fresh Ubuntu VM, needs sudo and network) install the toolchains and a CPU-only venv
#   run    (VM) read an extracted bundle (<bundle dir> is the "bundle" directory) and write receipts to <out dir>;
#          refuses unless ORRERY_QB_DISPOSABLE_VM=1 (generated code runs natively, unsandboxed):
#            ORRERY_QB_DISPOSABLE_VM=1 orrery-zero/ops/quality_baseline_vm.sh run <bundle dir> <out dir> [args...]
#          QB_ONLY="<label> ..." limits it to those checkpoints, QB_THREADS=N sets --threads (default nproc)
#   all    (VM) setup, extract <bundle.tar> into a fresh mktemp directory, then run: all <bundle.tar> <out dir> [args]
#
# The repository is only read: no file is written under it (bytecode caching is off, the venv, caches and outputs live
# outside it). Every command fails the script (set -euo pipefail). The run itself exits non-zero when an execution hit an
# infrastructure error (3) or a requested suite was not measured (4); that code is passed through.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REGISTRY="$REPO/orrery-zero/factory/import_external/config/eval_registry.json"
VENV="${QB_VENV:-$HOME/.venv-orrery-qb}"
export PYTHONDONTWRITEBYTECODE=1

die() { echo "quality_baseline_vm: $*" >&2; exit 1; }
need() { [ -n "${!1:-}" ] || die "set $1 (see the header of this script)"; }

pick_python() {  # a Python that really runs (on Windows `python3` is often a Store stub that prints nothing)
    local c
    for c in "${PYTHON:-}" python3 python; do
        [ -n "$c" ] && "$c" -c 'import json' >/dev/null 2>&1 && { PYTHON="$c"; return 0; }
    done
    die "no working python3/python on PATH (set PYTHON)"
}

registry_files() {  # registry paths under one root, one per line
    "${PYTHON:-python3}" - "$REGISTRY" "$1" <<'PY'
import json, sys
reg = json.load(open(sys.argv[1], encoding="utf-8"))
for e in reg["entries"]:
    if e.get("root") == sys.argv[2]:
        print(e["path"])
PY
}

copy_file() {  # copy_file <src> <dest>: a regular, non-dot file only
    case "$(basename "$1")" in .*) die "refusing to pack a dotfile: $1" ;; esac
    [ -f "$1" ] || die "missing: $1"
    mkdir -p "$(dirname "$2")"
    cp "$1" "$2"
}

stage_common() {  # stage_common <stage dir>: registry files, the anchor, the optional training manifest and histogram
    local stage="$1" rel root src
    mkdir -p "$stage/bundle/checkpoints"
    for root in evalsets scratch work; do
        case "$root" in evalsets) src="$EVALSETS" ;; scratch) src="$SCRATCH" ;; *) src="$WORK" ;; esac
        [ -n "$(registry_files "$root")" ] || die "the eval registry lists no files for root $root (no working python?)"
        while IFS= read -r rel; do
            rel="${rel%$'\r'}"
            copy_file "$src/$rel" "$stage/bundle/$root/$rel"
        done < <(registry_files "$root")
    done
    copy_file "$EVALSETS/manifest.json" "$stage/bundle/evalsets/manifest.json"
    copy_file "$ANCHOR/anchor_manifest.json" "$stage/bundle/anchor/anchor_manifest.json"
    copy_file "$ANCHOR/anchor_docs.jsonl" "$stage/bundle/anchor/anchor_docs.jsonl"
    if [ -n "${TRAINING_MANIFEST:-}" ]; then
        cp "$TRAINING_MANIFEST" "$stage/bundle/training_manifest.json"
    fi
    # the token histogram of the shard scan (optional): lets the VM run the under-trained-token scan
    if [ -n "${TOKEN_HISTOGRAM:-}" ]; then
        copy_file "$TOKEN_HISTOGRAM" "$stage/bundle/token_histogram.npy"
    fi
}

stage_ckpt() {  # stage_ckpt <stage dir> <ckpt/hf>: one checkpoint, labelled by its parent directory name
    local stage="$1" ckpt="${2%/}" name dest f base
    name="$(basename "$(dirname "$ckpt")")"
    [ -f "$ckpt/config.json" ] || die "not an HF checkpoint dir: $ckpt"
    [ ! -e "$stage/bundle/checkpoints/$name" ] || die "two checkpoints share the parent name $name"
    dest="$stage/bundle/checkpoints/$name/$(basename "$ckpt")"
    for f in "$ckpt"/*; do
        base="$(basename "$f")"
        case "$base" in
            config.json|model*.safetensors|model.safetensors.index.json|tokenizer*|generation_config.json\
            |special_tokens_map.json|*.py) [ -f "$f" ] && copy_file "$f" "$dest/$base" ;;
        esac
    done
    [ -n "$(ls "$dest"/*.safetensors 2>/dev/null)" ] || die "no safetensors weights in $ckpt"
    if [ -f "$(dirname "$ckpt")/stage_receipt.json" ]; then
        copy_file "$(dirname "$ckpt")/stage_receipt.json" "$stage/bundle/checkpoints/$name/stage_receipt.json"
    fi
}

cmd_pack() {
    local tarball="${1:?usage: pack <bundle.tar> <ckpt/hf> [<ckpt/hf> ...]}"
    shift
    [ "$#" -gt 0 ] || die "usage: pack <bundle.tar> <ckpt/hf> [<ckpt/hf> ...]"
    need EVALSETS; need ANCHOR; need SCRATCH; need WORK
    pick_python
    STAGE="$(mktemp -d)"
    trap 'rm -rf "${STAGE:-}"' EXIT
    stage_common "$STAGE"
    local ckpt
    for ckpt in "$@"; do stage_ckpt "$STAGE" "$ckpt"; done
    tar -C "$STAGE" -cf - bundle > "$tarball"  # via stdout: GNU tar would read "C:/..." as a remote host
    echo "wrote $tarball"
}

cmd_pack_parts() {  # the same content as pack, split: common.tar + one ckpt-<label>.tar per checkpoint (all under bundle/)
    local outdir="${1:?usage: pack-parts <out dir> <ckpt/hf> [<ckpt/hf> ...]}"
    shift
    [ "$#" -gt 0 ] || die "usage: pack-parts <out dir> <ckpt/hf> [<ckpt/hf> ...]"
    need EVALSETS; need ANCHOR; need SCRATCH; need WORK
    pick_python
    mkdir -p "$outdir"
    STAGE="$(mktemp -d)"
    trap 'rm -rf "${STAGE:-}"' EXIT
    stage_common "$STAGE/common"
    tar -C "$STAGE/common" -cf - bundle > "$outdir/common.tar"
    echo "wrote $outdir/common.tar"
    local ckpt name
    for ckpt in "$@"; do
        ckpt="${ckpt%/}"
        name="$(basename "$(dirname "$ckpt")")"
        stage_ckpt "$STAGE/ckpt-$name" "$ckpt"
        tar -C "$STAGE/ckpt-$name" -cf - bundle > "$outdir/ckpt-$name.tar"
        echo "wrote $outdir/ckpt-$name.tar"
        rm -rf "$STAGE/ckpt-$name"
    done
}

cmd_setup() {
    command -v apt-get >/dev/null 2>&1 || die "setup expects a Debian/Ubuntu image (apt-get)"
    . /etc/os-release
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-venv python3-pip git g++ bash coreutils \
        util-linux bsdextrautils wget ca-certificates iptables procps curl
    # .NET from the Ubuntu archive; the Microsoft repository (added for PowerShell) must not replace it with its own
    # dotnet packages (mixing the two breaks the SDK), so it is pinned below the archive for those packages.
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y dotnet-sdk-8.0
    if ! command -v pwsh >/dev/null 2>&1; then
        local deb
        deb="$(mktemp --suffix=.deb)"
        wget -q -O "$deb" "https://packages.microsoft.com/config/ubuntu/${VERSION_ID}/packages-microsoft-prod.deb"
        sudo dpkg -i "$deb"
        rm -f "$deb"
        printf 'Package: dotnet* aspnet* netstandard*\nPin: origin "packages.microsoft.com"\nPin-Priority: -10\n' \
            | sudo tee /etc/apt/preferences.d/orrery-no-microsoft-dotnet >/dev/null
        sudo apt-get update
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y powershell
    fi
    python3 -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip
    # CPU wheel of the pinned torch first, so requirements.txt finds torch==2.14.1 satisfied (2.14.1+cpu)
    "$VENV/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1"
    "$VENV/bin/python" -m pip install -r "$REPO/requirements.txt" "numpy==2.5.5"
    for tool in g++ dotnet pwsh bash rev git; do
        printf '%-7s ' "$tool"; command -v "$tool" || die "$tool not on PATH after setup"
    done
}

cmd_run() {
    local bundle="${1:?usage: run <bundle dir> <out dir> [args...]}" out="${2:?usage: run <bundle dir> <out dir> [args...]}"
    shift 2
    [ "${ORRERY_QB_DISPOSABLE_VM:-}" = 1 ] || die "run executes model-generated code natively: only on a disposable VM \
created with --no-service-account --no-scopes, and only with ORRERY_QB_DISPOSABLE_VM=1 set"
    bundle="$(cd "$bundle" && pwd)"
    [ -x "$VENV/bin/python" ] || die "no venv at $VENV: run setup first"
    [ -d "$bundle/evalsets" ] && [ -f "$bundle/anchor/anchor_manifest.json" ] || die "$bundle is not an unpacked bundle"
    mkdir -p "$out"
    out="$(cd "$out" && pwd)"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:--1}"
    export ORRERY_PUBLIC_EVAL_ROOT="$bundle/evalsets"
    export ORRERY_EVAL_SCRATCH_ROOT="$bundle/scratch"
    export ORRERY_EVAL_WORK_ROOT="$bundle/work"
    export ORRERY_WORK_ROOT="$bundle/work"
    export ORRERY_MULTILANG_CACHE_DIR="${ORRERY_MULTILANG_CACHE_DIR:-$HOME/.cache/orrery/multilang}"
    export DOTNET_CLI_TELEMETRY_OPTOUT=1
    local ckpts=() c
    for c in "$bundle"/checkpoints/*/*/config.json; do
        # QB_ONLY (optional): space-separated checkpoint labels (the parent directory name); others are skipped
        if [ -f "$c" ] && { [ -z "${QB_ONLY:-}" ] || [[ " $QB_ONLY " == *" $(basename "$(dirname "$(dirname "$c")")") "* ]]; }; then
            ckpts+=("$(dirname "$c")")
        fi
    done
    [ "${#ckpts[@]}" -gt 0 ] || die "no checkpoints under $bundle/checkpoints (QB_ONLY='${QB_ONLY:-}')"
    local extra=()
    [ -f "$bundle/training_manifest.json" ] && extra+=(--training-manifest "$bundle/training_manifest.json")
    cd "$REPO"
    "$VENV/bin/python" -m orrery.quality_baseline run --checkpoints "${ckpts[@]}" --anchor "$bundle/anchor" \
        --out-dir "$out" --evalsets-root "$bundle/evalsets" --allow-unsandboxed-exec \
        --execution-environment "${QB_EXECUTION_ENVIRONMENT:-disposable-gcp-vm}" --threads "${QB_THREADS:-$(nproc)}" \
        "${extra[@]}" "$@"
}

cmd_all() {
    local tarball="${1:?usage: all <bundle.tar> <out dir> [args...]}" out="${2:?usage: all <bundle.tar> <out dir> [args...]}"
    shift 2
    [ "${ORRERY_QB_DISPOSABLE_VM:-}" = 1 ] || die "set ORRERY_QB_DISPOSABLE_VM=1 (see run)"
    cmd_setup
    local dest
    dest="$(mktemp -d)"
    case "$(realpath "$dest")/" in "$(realpath "$REPO")"/*) die "mktemp gave a directory inside the checkout: $dest" ;; esac
    tar -C "$dest" -xf - < "$tarball"
    cmd_run "$dest/bundle" "$out" "$@"
}

case "${1:-}" in
    pack) shift; cmd_pack "$@" ;;
    pack-parts) shift; cmd_pack_parts "$@" ;;
    setup) shift; cmd_setup "$@" ;;
    run) shift; cmd_run "$@" ;;
    all) shift; cmd_all "$@" ;;
    *) sed -n '2,28p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
