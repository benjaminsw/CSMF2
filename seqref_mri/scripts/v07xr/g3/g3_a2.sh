#!/usr/bin/env bash
# SEQREF-V07XRG3 v0.1 -- g3_a2.sh: seed-101 standalone lambda probes (GPU)
# LIFETIME: EPHEMERAL
source "$(dirname "$0")/g3_common.sh"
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
sha256sum "$G"/probes/*.json
echo "G3-A2 PASS"
