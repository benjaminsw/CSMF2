#!/usr/bin/env bash
# SEQREF-V07XRSH v0.2 -- scripts/v07xr/v07xr_run.sh
# LIFETIME: KEEP
# =============================================================================
# Purpose: L of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): host launcher for
#   every V07XR step. One step per call; each call is a separate gate action
#   (278 §5) and runs only when that gate is authorised.
#   * Runs from the repository root (derived from this file); python from
#     $V07XR_PY (default: python).
#   * Production steps refuse a dirty tree under seqref_mri/src or
#     seqref_mri/scripts/v07xr (the run identity hashes that code).
#   * Logs: seqref_mri/results/v07xr/logs/<step>_<UTC>.log (stdout+stderr),
#     headed by git HEAD, host, python and the full command; the step's own
#     exit code is returned (pipefail).
#   Steps:
#     selftest PART               T1 synthetic part (g0a..g0e)
#     dryrun OUT                  A3 synthetic end-to-end
#     manifest V02_DIR OUT_DIR    M1 build (G2)
#     calib SPLIT SHA DATA P0S OUT_DIR       M2 (G2)
#     implcheck SPLIT SHA CALIB CALIB_SHA DATA OUT  G2 Class-A rerun (v0.2)
#     probe CONFIG RECORD         lambda probe record (G3 / G4b)
#     timing CONFIG SCRATCH OUT   P one-epoch preflight (G3)
#     train CONFIG                M5 fit or resume (G4 / G5)
#     fitpanels RUN_DIR SPLIT SHA OUT        M8 end-of-fit panels
#     seal RUNS_JSON SPLIT SHA OUT           M7 seal (G6)
#     evaluate SEAL SHA DATA OUT [DEVICE]    M7 single sealed test (G7)
#     paper SEAL SHA EVAL_DIR OUT            M8 Table 1, Figures 2-5 (G7)
#   No fallback: unknown steps or wrong argument counts exit 2.
#
# Changelog
#   v0.2 (2026-12-01): `implcheck` step (G2 Class-A rerun against the
#     V07XR calibration; refuses a dirty tree).
#   v0.1 (2026-12-01): initial launcher.
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"         # contains seqref_mri/
PY="${V07XR_PY:-python}"
LOGDIR="${ROOT}/seqref_mri/results/v07xr/logs"

die() { echo "[SEQREF-V07XRSH] ERROR: $*" >&2; exit 2; }
need() { [ "$1" -eq "$2" ] || die "step '${STEP}' needs $2 argument(s), got $1"; }

[ $# -ge 1 ] || die "usage: v07xr_run.sh STEP [ARGS...]"
STEP="$1"; shift
cd "${ROOT}"

clean_tree() {
  git rev-parse --is-inside-work-tree >/dev/null 2>&1 \
    || die "not a git work tree: ${ROOT}"
  local dirty
  dirty="$(git status --porcelain -- seqref_mri/src seqref_mri/scripts/v07xr \
           | grep -v -E '(__pycache__/|\.pyc$)' || true)"
  [ -z "${dirty}" ] || die "uncommitted changes under src/ or scripts/v07xr/:
${dirty}"
}

M="seqref_mri.scripts.v07xr"
case "${STEP}" in
  selftest)  need $# 1; CMD=("${PY}" -m "${M}.v07xr_selftest" --part "$1") ;;
  dryrun)    need $# 1; CMD=("${PY}" -m "${M}.v07xr_dryrun" --out "$1") ;;
  manifest)  need $# 2; clean_tree
             CMD=("${PY}" -m "${M}.v07xr_manifest" --mode build \
                  --v02-manifests "$1" --out-dir "$2") ;;
  calib)     need $# 5; clean_tree
             CMD=("${PY}" -m "${M}.v07xr_calib" --split-manifest "$1" \
                  --split-sha256 "$2" --data-root "$3" --p0s-facts "$4" \
                  --out-dir "$5") ;;
  implcheck) need $# 6; clean_tree
             CMD=("${PY}" -m "${M}.v07xr_implcheck" --split-manifest "$1" \
                  --split-sha256 "$2" --calib-facts "$3" --calib-sha256 "$4" \
                  --data-root "$5" --out-dir "$6") ;;
  probe)     need $# 2; clean_tree
             CMD=("${PY}" -m "${M}.v07xr_train" --mode probe --config "$1" \
                  --probe-out "$2") ;;
  timing)    need $# 3; clean_tree
             CMD=("${PY}" -m "${M}.v07xr_timing" --config "$1" \
                  --scratch "$2" --out "$3") ;;
  train)     need $# 1; clean_tree
             CMD=("${PY}" -m "${M}.v07xr_train" --config "$1") ;;
  fitpanels) need $# 4
             CMD=("${PY}" -m "${M}.v07xr_figs" fit --run-dir "$1" \
                  --split-manifest "$2" --split-sha256 "$3" --out "$4") ;;
  seal)      need $# 4; clean_tree
             CMD=("${PY}" -m "${M}.v07xr_eval" seal --runs "$1" \
                  --split-manifest "$2" --split-sha256 "$3" --out "$4") ;;
  evaluate)  [ $# -eq 4 ] || [ $# -eq 5 ] || die "evaluate needs 4 or 5 args"
             clean_tree
             CMD=("${PY}" -m "${M}.v07xr_eval" evaluate --seal "$1" \
                  --seal-sha256 "$2" --data-root "$3" --out "$4" \
                  --device "${5:-cuda}") ;;
  paper)     need $# 4
             CMD=("${PY}" -m "${M}.v07xr_figs" paper --seal "$1" \
                  --seal-sha256 "$2" --eval-dir "$3" --out "$4") ;;
  *) die "unknown step '${STEP}'" ;;
esac

mkdir -p "${LOGDIR}"
LOG="${LOGDIR}/${STEP}_$(date -u +%Y%m%dT%H%M%SZ).log"
{
  echo "# SEQREF-V07XRSH v0.2 step=${STEP} utc=$(date -u +%FT%TZ)"
  echo "# host=$(hostname) head=$(git rev-parse HEAD 2>/dev/null || echo none)"
  echo "# python=$(${PY} -c 'import sys; print(sys.version.split()[0])')"
  printf '# cmd='; printf '%q ' "${CMD[@]}"; echo
} > "${LOG}"
set +e
"${CMD[@]}" 2>&1 | tee -a "${LOG}"
RC=${PIPESTATUS[0]}
set -e
echo "# exit=${RC}" >> "${LOG}"
echo "[SEQREF-V07XRSH] ${STEP} exit ${RC}; log ${LOG}" >&2
exit "${RC}"
