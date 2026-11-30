#!/usr/bin/env bash
set -euo pipefail
root=${1:-$HOME/fdb/vllm-omni-cap}
patchfile=$(cd "$(dirname "$0")" && pwd)/trace.patch
if patch -d "$root" -p1 --dry-run --forward < "$patchfile" >/dev/null 2>&1; then
  patch -d "$root" -p1 --forward < "$patchfile"
elif patch -d "$root" -p1 --dry-run --reverse < "$patchfile" >/dev/null 2>&1; then
  echo "Trace patch already applied"
else
  echo "Patch differs from this source; refusing partial application" >&2; exit 1
fi
