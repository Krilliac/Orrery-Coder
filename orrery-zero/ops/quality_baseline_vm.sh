#!/usr/bin/env bash
# Quality baseline on a disposable Linux VM (docs/EVALUATION.md, "Running on a disposable Linux VM").
#
#   pack   (source machine: Linux, macOS or Git Bash on Windows) collect everything the run reads into one tarball:
#            EVALSETS=<public eval export>  ANCHOR=<anchor dir>  SCRATCH=<coder scratch tree>  WORK=<work root>
#            CHECKPOINTS="<ckpt/hf> [<ckpt/hf> ...]"  [TRAINING_MANIFEST=<shard manifest.json>]
#            orrery-zero/ops/quality_baseline_vm.sh pack <bundle.tar>
#   setup  (fresh Ubuntu VM, needs sudo and network) install the toolchains and a CPU-only venv
#   run    (VM) read an extracted bundle (<bundle dir> is the "bundle" directory) and write receipts to <out dir>
#            orrery-zero/ops/quality_baseline_vm.sh run <bundle dir> <out dir> [extra quality_baseline run args...]
#   all    (VM) setup, extract <bundle.tar> next to it, then run: all <bundle.tar> <out dir> [extra args...]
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

registry_files() {  # registry paths under one root, one per line
    "${PYTHON:-python3}" - "$REGISTRY" "$1" <<'PY'
import json, sys
reg = json.load(open(sys.argv[1], encoding="utf-8"))
for e in reg["entries"]:
    if e.get("root") == sys.argv[2]:
        print(e["path"])
PY
}

cmd_pack() {
    local tarball="${1:?usage: pack <bundle.tar>}"
    need EVALSETS; need ANCHOR; need SCRATCH; need WORK; need CHECKPOINTS
    command -v "${PYTHON:-python3}" >/dev/null 2>&1 || PYTHON=python
    STAGE="$(mktemp -d)"
    trap 'rm -rf "${STAGE:-}"' EXIT
    local stage="$STAGE"
    mkdir -p "$stage/bundle/scratch" "$stage/bundle/work" "$stage/bundle/checkpoints"
    cp -R "$EVALSETS" "$stage/bundle/evalsets"
    cp -R "$ANCHOR" "$stage/bundle/anchor"
    local rel
    for root in scratch work; do
        local src
        if [ "$root" = scratch ]; then src="$SCRATCH"; else src="$WORK"; fi
        while IFS= read -r rel; do
            rel="${rel%$'\r'}"
            [ -f "$src/$rel" ] || die "$root file missing: $rel (under $root root)"
            mkdir -p "$stage/bundle/$root/$(dirname "$rel")"
            cp "$src/$rel" "$stage/bundle/$root/$rel"
        done < <(registry_files "$root")
    done
    local ckpt name
    for ckpt in $CHECKPOINTS; do
        ckpt="${ckpt%/}"
        name="$(basename "$(dirname "$ckpt")")"
        [ -f "$ckpt/config.json" ] || die "not an HF checkpoint dir: $ckpt"
        [ ! -e "$stage/bundle/checkpoints/$name" ] || die "two checkpoints share the parent name $name"
        mkdir -p "$stage/bundle/checkpoints/$name"
        cp -R "$ckpt" "$stage/bundle/checkpoints/$name/$(basename "$ckpt")"
        if [ -f "$(dirname "$ckpt")/stage_receipt.json" ]; then
            cp "$(dirname "$ckpt")/stage_receipt.json" "$stage/bundle/checkpoints/$name/"
        fi
    done
    if [ -n "${TRAINING_MANIFEST:-}" ]; then
        cp "$TRAINING_MANIFEST" "$stage/bundle/training_manifest.json"
    fi
    tar -C "$stage" -cf - bundle > "$tarball"  # via stdout: GNU tar would read "C:/..." as a remote host
    echo "wrote $tarball"
}

cmd_setup() {
    command -v apt-get >/dev/null 2>&1 || die "setup expects a Debian/Ubuntu image (apt-get)"
    . /etc/os-release
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-venv python3-pip git g++ bash coreutils \
        util-linux bsdextrautils wget ca-certificates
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
        [ -f "$c" ] && ckpts+=("$(dirname "$c")")
    done
    [ "${#ckpts[@]}" -gt 0 ] || die "no checkpoints under $bundle/checkpoints"
    local extra=()
    [ -f "$bundle/training_manifest.json" ] && extra+=(--training-manifest "$bundle/training_manifest.json")
    cd "$REPO"
    "$VENV/bin/python" -m orrery.quality_baseline run --checkpoints "${ckpts[@]}" --anchor "$bundle/anchor" \
        --out-dir "$out" --evalsets-root "$bundle/evalsets" --allow-unsandboxed-exec \
        --execution-environment "${QB_EXECUTION_ENVIRONMENT:-disposable-gcp-vm}" --threads "$(nproc)" \
        "${extra[@]}" "$@"
}

cmd_all() {
    local tarball="${1:?usage: all <bundle.tar> <out dir> [args...]}" out="${2:?usage: all <bundle.tar> <out dir> [args...]}"
    shift 2
    cmd_setup
    local dest
    dest="$(dirname "$(realpath "$tarball")")"
    tar -C "$dest" -xf - < "$tarball"
    cmd_run "$dest/bundle" "$out" "$@"
}

case "${1:-}" in
    pack) shift; cmd_pack "$@" ;;
    setup) shift; cmd_setup "$@" ;;
    run) shift; cmd_run "$@" ;;
    all) shift; cmd_all "$@" ;;
    *) sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
