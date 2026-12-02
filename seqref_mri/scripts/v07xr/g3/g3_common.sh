# SEQREF-V07XRG3 v0.1 -- g3_common.sh (sourced by g3_a1/a2/a3.sh)
# LIFETIME: EPHEMERAL
set -euo pipefail
cd /home/benjamin/CSMFII
[[ $(git rev-parse HEAD) == f46c4bb* ]] || { echo "HEAD is not f46c4bb"; exit 1; }
export V07XR_PY="$PWD/seqref_mri/.venv_mri/bin/python"
L=seqref_mri/scripts/v07xr/v07xr_run.sh
G=seqref_mri/results/v07xr/g3
mkdir -p "$G/configs" "$G/probes"
