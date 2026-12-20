#!/usr/bin/env bash
# Generate a CPU flamegraph for the FrameForge engine (CLAUDE.md 7.5).
#
# Requires Linux `perf` and Brendan Gregg's FlameGraph scripts
# (https://github.com/brendangregg/FlameGraph, CDDL-1.0, see THIRD_PARTY.md
# -- cloned by this script into a local ignored dir, not vendored, since
# the scripts themselves are never linked into any shipped binary).
#
# Not runnable on the Windows dev machine (no perf); CI runs it in the
# `profile` workflow (.github/workflows/profile.yml) and uploads the SVG.
#
# Env overrides: FRAMEFORGE_PERF_FREQ (default 999 Hz) and
# FRAMEFORGE_PERF_CALLGRAPH (default "-g", frame pointers; use
# "--call-graph dwarf" to unwind through libraries built without them,
# such as the prebuilt ONNX Runtime).
#
# Usage:
#   ./scripts/flamegraph.sh <path-to-frameforge-binary> [-- <binary args>]
#
# Example:
#   ./scripts/flamegraph.sh engine/build/frameforge -- \
#     --model export/temporal.onnx --input data/rendered/scene_a/seq_01/lr \
#     --output /tmp/out --threads 4
set -euo pipefail

BINARY="${1:?usage: flamegraph.sh <binary> [-- <args>]}"
shift
if [[ "${1:-}" == "--" ]]; then shift; fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
FLAMEGRAPH_DIR="${REPO_ROOT}/.flamegraph_tools"
OUT_DIR="${REPO_ROOT}/docs"
STAMP="$(date +%Y%m%d_%H%M%S)"
PERF_DATA="/tmp/frameforge_perf_${STAMP}.data"
OUT_SVG="${OUT_DIR}/flamegraph_${STAMP}.svg"

if ! command -v perf >/dev/null 2>&1; then
  echo "error: 'perf' not found. Install it (e.g. 'sudo apt install linux-tools-common" >&2
  echo "linux-tools-\$(uname -r)') -- this script only runs on Linux with perf available." >&2
  exit 1
fi

if [[ ! -d "${FLAMEGRAPH_DIR}" ]]; then
  echo "cloning FlameGraph scripts to ${FLAMEGRAPH_DIR}"
  git clone --depth 1 https://github.com/brendangregg/FlameGraph.git "${FLAMEGRAPH_DIR}"
fi

FREQ="${FRAMEFORGE_PERF_FREQ:-999}"
read -r -a CALLGRAPH <<< "${FRAMEFORGE_PERF_CALLGRAPH:--g}"
echo "recording: perf record -F ${FREQ} ${CALLGRAPH[*]} -o ${PERF_DATA} -- ${BINARY} $*"
perf record -F "${FREQ}" "${CALLGRAPH[@]}" -o "${PERF_DATA}" -- "${BINARY}" "$@"

# Flat self-time tables next to the SVG, for the "where the time goes" write-up.
perf report -i "${PERF_DATA}" --stdio --no-children --sort dso > "${OUT_DIR}/perf_by_dso_${STAMP}.txt" 2>/dev/null || true
perf report -i "${PERF_DATA}" --stdio --no-children --sort dso,symbol --percent-limit 0.5 \
  > "${OUT_DIR}/perf_by_symbol_${STAMP}.txt" 2>/dev/null || true

echo "generating flamegraph -> ${OUT_SVG}"
perf script -i "${PERF_DATA}" \
  | "${FLAMEGRAPH_DIR}/stackcollapse-perf.pl" \
  | "${FLAMEGRAPH_DIR}/flamegraph.pl" --title "FrameForge engine CPU profile (${STAMP})" \
  > "${OUT_SVG}"

echo "wrote ${OUT_SVG}"
echo "commit this SVG to docs/ per CLAUDE.md 7.5, and update docs/RESULTS.md's"
echo "\"where the time goes\" section with what it shows."
