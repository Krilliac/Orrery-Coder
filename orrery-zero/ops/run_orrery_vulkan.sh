#!/usr/bin/env bash
# Opt-in Linux RX 9060 XT generation; does not install drivers or start training.
set -euo pipefail

usage() {
    echo "Usage: $0 BIN_DIR MODEL.gguf MODEL_SHA256 PROMPT" >&2
    echo "Optional: ORRERY_FLASH_ATTN=on|off (default on), ORRERY_GPU_LOCK=/path/to/shared.lock" >&2
}

fail() { echo "orrery-vulkan: $*" >&2; exit 1; }

if [[ $# == 1 && $1 == --help ]]; then usage; exit 0; fi
if [[ $# != 4 || -z $4 ]]; then usage; exit 2; fi
bin=$(cd -- "$1" && pwd -P) || fail "BIN_DIR does not exist"
model=$2
checksum=$3
prompt=$4
flash=${ORRERY_FLASH_ATTN:-on}
[[ $flash == on || $flash == off ]] || fail "ORRERY_FLASH_ATTN must be on or off"
[[ $checksum =~ ^[0-9a-fA-F]{64}$ ]] || fail "expected a SHA-256 hex digest"
[[ -f $model && -r $model ]] || fail "model is not a readable file"
[[ -x $bin/llama-bench && -x $bin/llama-completion ]] || fail "both llama-bench and llama-completion are required"

# Use the shared library actually resolved for llama-completion, not a sibling
# file which might be bypassed by the dynamic loader.
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset GGML_VK_FORCE_MMVQ GGML_VK_DISABLE_MMVQ GGML_VK_PERF_LOGGER
deps=$(LC_ALL=C ldd "$bin/llama-completion") || fail "could not resolve runtime libraries"
lib=$(awk '$1 ~ /^libllama\.so(\.[0-9]+)*$/ && $2 == "=>" { sub(/^[ \t]*[^ \t]+[ \t]+=>[ \t]+/, ""); sub(/[ \t]+\([^)]*\)[ \t]*$/, ""); print; exit }' <<< "$deps")
[[ -n $lib && -r $lib ]] && grep -aFq 'attn_v_residual' "$lib" ||
    fail "runtime lacks the Orrery value-residual extension; use the pinned patched build"

actual=$(sha256sum < "$model") || fail "could not hash model"
[[ ${actual%% *} == "${checksum,,}" ]] || fail "GGUF SHA-256 mismatch"

if [[ -n ${ORRERY_GPU_LOCK:-} ]]; then
    exec 9>>"$ORRERY_GPU_LOCK"
    flock -n 9 || fail "GPU lock is already held"
fi
devices=$(timeout 12s "$bin/llama-bench" --list-devices 2>&1) ||
    fail "could not enumerate Vulkan devices: $devices"
device=$(sed -nE 's/^[[:space:]]*(Vulkan[0-9]+):.*AMD Radeon RX 9060 XT.*RADV GFX1200.*/\1/p' <<< "$devices")
[[ $device =~ ^Vulkan[0-9]+$ ]] || fail "expected exactly one AMD Radeon RX 9060 XT (RADV GFX1200)"

exec timeout --kill-after=8s 90s "$bin/llama-completion" -m "$model" --device "$device" \
    -ngl 99 -fa "$flash" -c 4352 --no-conversation --no-display-prompt --simple-io -n 128 -p "$prompt"
