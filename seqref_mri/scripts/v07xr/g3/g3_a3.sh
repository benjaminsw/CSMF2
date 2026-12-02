#!/usr/bin/env bash
# SEQREF-V07XRG3 v0.1 -- g3_a3.sh: one-epoch timing preflight (GPU, batch 32)
# LIFETIME: EPHEMERAL
source "$(dirname "$0")/g3_common.sh"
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
sha256sum "$G"/timing_*.json
echo "G3-A3 PASS"
