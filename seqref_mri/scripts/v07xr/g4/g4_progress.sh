#!/usr/bin/env bash
# SEQREF-V07XRG4P v0.2 -- g4_progress.sh: read-only progress check of a G4 fit
# LIFETIME: DIAGNOSTIC
# Usage: bash g4_progress.sh [tag]   (default nsf_alone_s101)
# Prints, per COMMITTED epoch (registered ledger): val PSNR, train total /
#   nll_per_dim / rec, patience stale + reference, epoch timing (joined by
#   epoch), disk peak, retained weights; then checkpoint files, run dir size,
#   free disk, GPU memory. Writes nothing.
# Changelog
#   v0.2 (2026-12-02): committed epochs from the ledger via g4_state.py
#     (train.total shown; restarts no longer duplicate epochs).
#   v0.1 (2026-12-02): first version.
set -euo pipefail
tag=${1:-nsf_alone_s101}
cd /home/benjamin/CSMFII
rd=seqref_mri/results/v07xr/g4/$tag
[[ -d $rd ]] || { echo "[G4P] ERROR: no run dir $rd" >&2; exit 1; }
PYTHONPATH="$PWD" seqref_mri/.venv_mri/bin/python seqref_mri/scripts/v07xr/g4/g4_state.py progress "$rd"
echo "--- checkpoint files:"; find "$rd/store" -name '*.pt' -printf '%s %p\n' | sort -k2
echo "--- run dir size: $(du -sh "$rd" | cut -f1); free: $(df -h --output=avail "$rd" | tail -1)"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader || true
