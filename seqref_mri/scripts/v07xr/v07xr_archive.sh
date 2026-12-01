#!/usr/bin/env bash
# SEQREF-V07XRSH v0.1 -- scripts/v07xr/v07xr_archive.sh
# LIFETIME: KEEP
# =============================================================================
# Purpose: L of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): tree 272 §4 code
#   preservation BEFORE a script is replaced or deleted.
#   Usage: v07xr_archive.sh ARCHIVE_CHECKOUT DEST_SUBDIR "MESSAGE" FILE...
#   * ARCHIVE_CHECKOUT is a designated archive repository or approved
#     separate checkout; refused if it is the pinned campaign repository
#     (same git toplevel as this script) or has uncommitted changes.
#   * Refuses checkpoints, datasets and large files (*.pt *.pth *.npz *.npy
#     *.h5 *.hdf5 *.ckpt, or > 5 MB) and anything resembling credentials.
#   * Copies the files into DEST_SUBDIR, `git add -f` (.gitignore excludes
#     *.sh), commits, pushes to the tracked upstream, then verifies the
#     remote branch head equals the new commit (git ls-remote).
#   * Prints one EXEC line per file: repository URL, path, commit SHA, file
#     sha256 -- record these in 279. On any failure the originals are left
#     untouched (this script never deletes or edits them).
#
# Changelog
#   v0.1 (2026-12-01): initial archive helper.
# =============================================================================
set -euo pipefail

die() { echo "[SEQREF-V07XRSH] ERROR: $*" >&2; exit 2; }
[ $# -ge 4 ] || die "usage: v07xr_archive.sh ARCHIVE_CHECKOUT DEST_SUBDIR MESSAGE FILE..."
ARCH="$(cd "$1" && pwd)"; DEST="$2"; MSG="$3"; shift 3

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIN_TOP="$(git -C "${HERE}" rev-parse --show-toplevel)"
ARCH_TOP="$(git -C "${ARCH}" rev-parse --show-toplevel)" \
  || die "${ARCH} is not a git checkout"
[ "${ARCH_TOP}" != "${PIN_TOP}" ] \
  || die "archive checkout is the pinned campaign repository (272 §4)"
[ -z "$(git -C "${ARCH_TOP}" status --porcelain)" ] \
  || die "archive checkout has uncommitted changes"
case "${DEST}" in /*|*..*) die "DEST_SUBDIR must be relative, without '..'";; esac
UPSTREAM="$(git -C "${ARCH_TOP}" rev-parse --abbrev-ref --symbolic-full-name '@{u}')" \
  || die "archive branch has no upstream"
REMOTE="${UPSTREAM%%/*}"; BRANCH="${UPSTREAM#*/}"
URL="$(git -C "${ARCH_TOP}" remote get-url "${REMOTE}")"

for f in "$@"; do
  [ -f "${f}" ] || die "not a file: ${f}"
  case "${f}" in
    *.pt|*.pth|*.npz|*.npy|*.h5|*.hdf5|*.ckpt) die "checkpoint/data file refused: ${f}";;
    *.env|*credential*|*secret*|*token*|*.pem|*.key) die "credential-like file refused: ${f}";;
  esac
  [ "$(stat -c %s "${f}")" -le 5242880 ] || die "file > 5 MB refused: ${f}"
done

mkdir -p "${ARCH_TOP}/${DEST}"
declare -a REL
for f in "$@"; do
  b="$(basename "${f}")"
  [ ! -e "${ARCH_TOP}/${DEST}/${b}" ] \
    || cmp -s "${f}" "${ARCH_TOP}/${DEST}/${b}" \
    || die "different file already archived at ${DEST}/${b}; use a new DEST_SUBDIR"
  cp -p "${f}" "${ARCH_TOP}/${DEST}/${b}"
  REL+=("${DEST}/${b}")
done
git -C "${ARCH_TOP}" add -f -- "${REL[@]}"
if git -C "${ARCH_TOP}" diff --cached --quiet; then
  echo "[SEQREF-V07XRSH] files already archived unchanged; no new commit" >&2
else
  git -C "${ARCH_TOP}" commit -q -m "${MSG}"
fi
SHA="$(git -C "${ARCH_TOP}" rev-parse HEAD)"
git -C "${ARCH_TOP}" push -q "${REMOTE}" "HEAD:${BRANCH}" \
  || die "push failed; originals retained"
RSHA="$(git -C "${ARCH_TOP}" ls-remote "${REMOTE}" "refs/heads/${BRANCH}" | cut -f1)"
[ "${RSHA}" = "${SHA}" ] || die "remote head ${RSHA} != ${SHA}; originals retained"
for i in "${!REL[@]}"; do
  sum="$(sha256sum "${ARCH_TOP}/${REL[$i]}" | cut -d' ' -f1)"
  echo "EXEC: repo=${URL} path=${REL[$i]} commit=${SHA} sha256=${sum}"
done
