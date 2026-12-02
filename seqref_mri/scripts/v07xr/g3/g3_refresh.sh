#!/usr/bin/env bash
# SEQREF-V07XRG3 v0.2 -- g3_refresh.sh: G3 rerun under M5 v0.7 (registered)
# LIFETIME: EPHEMERAL
# Usage: bash g3_refresh.sh <full commit sha of the M5 v0.7 registration>
# 1) g3r --device cuda (no override)  2) seed-101 probes  3) 1-epoch timings
# Outputs: seqref_mri/results/v07xr/g3/m5v07/ (write-once; reruns skip done steps)
set -euo pipefail
sha=${1:?commit sha required}
cd /home/benjamin/CSMFII
[[ $(git rev-parse HEAD) == "$sha" ]] || { echo "HEAD != $sha"; exit 1; }
[[ -z $(git status --porcelain -- seqref_mri/src seqref_mri/scripts/v07xr | grep -v -E '__pycache__/|\.pyc$' || true) ]] \
  || { echo "uncommitted changes under src/ or scripts/v07xr/"; exit 1; }
export V07XR_PY="$PWD/seqref_mri/.venv_mri/bin/python"
L=seqref_mri/scripts/v07xr/v07xr_run.sh
G=seqref_mri/results/v07xr/g3/m5v07
mkdir -p "$G/configs" "$G/probes"
export TMPDIR="$HOME/g3/diagnostics"; mkdir -p "$TMPDIR"

# 1. Same-GPU exact resume, registered trainer settings
if [[ ! -f "$G/g3r_cuda.PASS" ]]; then
  set -o pipefail
  "$V07XR_PY" -m seqref_mri.scripts.v07xr.v07xr_selftest --part g3r --device cuda \
    2>&1 | tee "$G/g3r_cuda.log"
  touch "$G/g3r_cuda.PASS"
fi

# 2. Standalone lambda probes (seed 101)
for arm in nsf_alone rnvp_alone; do
  [[ -f "$G/probes/$arm.json" ]] && { echo "$arm probe exists; skipping"; continue; }
  "$V07XR_PY" - "$arm" "$G" <<'PY'
import json, sys
arm, g = sys.argv[1:]
json.dump(dict(arm=arm, seed=101, lam=0.0, run_dir=f"{g}/probe_scratch_{arm}",
  data_root="seqref_mri/data/fastmri",
  split_manifest="seqref_mri/results/v07xr/split/v07xr_split_manifest.json",
  split_sha256="5596fed03645f3a28711800de6124fad6cc13f76c8275d04e6f97d17a50bde59",
  calib_facts="seqref_mri/results/v07xr/calib/v07xr_calib_facts.json",
  calib_sha256="63eb73429ed8fc393a962b6fecccdaf96c99b014f21beb06ac40986c64d2b0cd",
  device="cuda", max_epochs=100, fixture=False),
  open(f"{g}/configs/probe_{arm}.json", "w"), indent=1)
PY
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$G/probes/gpu_$arm.txt" &
  SMI=$!; trap 'kill $SMI 2>/dev/null || true' EXIT
  bash "$L" probe "$G/configs/probe_$arm.json" "$G/probes/$arm.json"
  kill $SMI; wait $SMI 2>/dev/null || true; trap - EXIT
  echo "$arm sampled GPU memory used (MiB, 500 ms samples): $(sort -n "$G/probes/gpu_$arm.txt" | tail -1)"
done

# 3. One-epoch timing preflight (scratch outside results/v07xr)
SCRATCH=$(mktemp -d /home/benjamin/CSMFII/seqref_mri/results/g3-timing.XXXXXX)
echo "SCRATCH=$SCRATCH"
for arm in nsf_alone rnvp_alone; do
  [[ -f "$G/timing_$arm.json" ]] && { echo "$arm timing exists; skipping"; continue; }
  "$V07XR_PY" - "$arm" "$G" <<'PY'
import json, sys, hashlib
arm, g = sys.argv[1:]
cfg = json.load(open(f"{g}/configs/probe_{arm}.json"))
rec = f"{g}/probes/{arm}.json"; raw = open(rec, "rb").read()
cfg.update(lam=json.loads(raw)["lambda"], lam_record=rec,
           lam_record_sha256=hashlib.sha256(raw).hexdigest(), run_dir=f"{g}/unused_{arm}")
json.dump(cfg, open(f"{g}/configs/timing_{arm}.json", "w"), indent=1)
PY
  bash "$L" timing "$G/configs/timing_$arm.json" "$SCRATCH" "$G/timing_$arm.json"
done
sha256sum "$G"/probes/*.json "$G"/timing_*.json
echo "G3-REFRESH PASS"
