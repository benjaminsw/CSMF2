#!/usr/bin/env bash
# SEQREF-V07XRG4 v0.2 -- g4_launch.sh: G4 standalone fits (6, sequential)
# LIFETIME: KEEP
# =============================================================================
# Purpose: G4 of SEQREF-MRI-V07XRPLAN (LudWiki 279 E14). Order: nsf_alone
#   s101, s202, s303, then rnvp_alone s101, s202, s303, via v07xr_run.sh train.
# Fixed inputs: G2 split + calibration; G3 seed-101 lambda records (m5v07),
#   one per family, shared by its three seeds. max_epochs 100; patience 15
#   stale epochs / +0.01 dB are M5 v0.7 constants.
# Usage: bash g4_launch.sh <full sha> [--configs-only]
#   Pass 1 writes all six configs (write-once; an existing one must equal the
#   regenerated one) and validates them with the trainer's check_config;
#   --configs-only stops there for review. Pass 2 runs the queue.
#   Re-running resumes: completed fits (registered-ledger check, g4_state.py)
#   are skipped; an interrupted fit, incl. an unterminated final ledger line,
#   is resumed and recovered by the trainer; a corrupt complete record, an
#   identity mismatch or any other run_end stops the queue.
# One launcher at a time: flock on results/v07xr/g4/g4.lock (held by the
#   train child too). No fallback/retry: first failure exits non-zero.
# Changelog
#   v0.2 (2026-12-02): run state via registered Ledger (g4_state.py), torn
#     tail left to the trainer, queue lock, all configs written and validated
#     before training (--configs-only), disk thresholds labelled estimates.
#   v0.1 (2026-12-02): first version for review.
# =============================================================================
set -euo pipefail
sha=${1:?full commit sha required}; mode=${2:-run}
[[ $mode == run || $mode == --configs-only ]] || { echo "[G4] ERROR: bad option $mode" >&2; exit 2; }
cd /home/benjamin/CSMFII
[[ $(git rev-parse HEAD) == "$sha" ]] || { echo "[G4] ERROR: HEAD != $sha" >&2; exit 1; }
export V07XR_PY="$PWD/seqref_mri/.venv_mri/bin/python"
S=(env PYTHONPATH="$PWD" "$V07XR_PY" seqref_mri/scripts/v07xr/g4/g4_state.py)
L=seqref_mri/scripts/v07xr/v07xr_run.sh
G=seqref_mri/results/v07xr/g4
P=seqref_mri/results/v07xr/g3/m5v07/probes
mkdir -p "$G/configs"
exec 9>"$G/g4.lock"
flock -n 9 || { echo "[G4] ERROR: another G4 launcher holds $G/g4.lock" >&2; exit 1; }
# Free-space guard: ESTIMATES, not measured (NSF ~13 retained 1.03 GB weight
# files + ~3.1 GB resume per fit; G3 measured only a 6.16 GB one-epoch peak).
declare -A MIN_FREE_GB=([nsf_alone]=25 [rnvp_alone]=5)
QUEUE=(nsf_alone:101 nsf_alone:202 nsf_alone:303 rnvp_alone:101 rnvp_alone:202 rnvp_alone:303)

sha256sum -c - <<EOS || { echo "[G4] ERROR: lambda record hash mismatch" >&2; exit 1; }
dcc956ab0f39ee581657497dae640cc8c606287971a8bda610a760f5c7debeb7  $P/nsf_alone.json
3589e5ec2404167fb39f19eb71273cd89ccdfe5d90f37de3c91af0973d7fed99  $P/rnvp_alone.json
EOS

# Pass 1: all six configs, then trainer validation
for q in "${QUEUE[@]}"; do
  arm=${q%:*}; seed=${q#*:}; tag="${arm}_s${seed}"
  "$V07XR_PY" - "$arm" "$seed" "$P" "$G/$tag" "$G/configs/$tag.json" <<'PY'
import json, sys, hashlib, pathlib
arm, seed, probes, rd, cfgp = sys.argv[1:]
rec = f"{probes}/{arm}.json"; raw = open(rec, "rb").read()
cfg = dict(arm=arm, seed=int(seed), lam=json.loads(raw)["lambda"], run_dir=rd,
  data_root="seqref_mri/data/fastmri",
  split_manifest="seqref_mri/results/v07xr/split/v07xr_split_manifest.json",
  split_sha256="5596fed03645f3a28711800de6124fad6cc13f76c8275d04e6f97d17a50bde59",
  calib_facts="seqref_mri/results/v07xr/calib/v07xr_calib_facts.json",
  calib_sha256="63eb73429ed8fc393a962b6fecccdaf96c99b014f21beb06ac40986c64d2b0cd",
  lam_record=rec, lam_record_sha256=hashlib.sha256(raw).hexdigest(),
  device="cuda", max_epochs=100, fixture=False)
txt = json.dumps(cfg, indent=1, sort_keys=True) + "\n"
p = pathlib.Path(cfgp)
if p.exists() and p.read_text() != txt:
    sys.exit(f"[G4] ERROR: {cfgp} differs from the regenerated config")
if not p.exists():
    p.write_text(txt)
PY
done
"${S[@]}" validate "$G"/configs/*.json
sha256sum "$G"/configs/*.json
[[ $mode == --configs-only ]] && { echo "[G4] configs written and validated; no training started"; exit 0; }

# Pass 2: queue
for q in "${QUEUE[@]}"; do
  arm=${q%:*}; seed=${q#*:}; tag="${arm}_s${seed}"; cfg="$G/configs/$tag.json"; rd="$G/$tag"
  st=$("${S[@]}" state "$rd" "$cfg") || { echo "[G4] ERROR: $tag state check failed; queue stopped" >&2; exit 1; }
  [[ $st == completed ]] && { echo "[G4] $tag completed; skipping"; continue; }
  free=$(df -BG --output=avail "$G" | tail -1 | tr -dc 0-9)
  (( free >= ${MIN_FREE_GB[$arm]} )) \
    || { echo "[G4] ERROR: ${free} GB free < ${MIN_FREE_GB[$arm]} GB (estimate) for $tag" >&2; exit 1; }
  echo "[G4] $(date -u +%FT%TZ) start $tag (state=$st, free=${free} GB)"
  rc=0; bash "$L" train "$cfg" || rc=$?
  (( rc == 0 )) || { echo "[G4] ERROR: $tag train exit $rc; queue stopped" >&2; exit 1; }
  st=$("${S[@]}" state "$rd" "$cfg") || { echo "[G4] ERROR: $tag state check failed after training" >&2; exit 1; }
  [[ $st == completed ]] || { echo "[G4] ERROR: $tag exited 0 with state $st" >&2; exit 1; }
  echo "[G4] $(date -u +%FT%TZ) done $tag"
done
echo "G4 PASS (6 fits completed)"
