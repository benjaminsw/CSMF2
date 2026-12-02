#!/usr/bin/env bash
# SEQREF-V07XRG3 v0.1 -- g3_a1.sh: CPU T1 suite + A3 dry run
# LIFETIME: EPHEMERAL
source "$(dirname "$0")/g3_common.sh"
for p in g0a g0b g0c g0d g0e g2; do bash "$L" selftest "$p"; done
bash "$L" dryrun "$G/a3"
echo "G3-A1 PASS"
