#!/usr/bin/env bash
# Deploy the verified commit tree to the AMD host (or a local directory) as a
# durable tree: a `git archive` tar of one commit, SHA256-verified before
# extraction, extracted into a sibling staging dir and atomically swapped into
# place. The sibling state dir next to the tree is never touched.
#
#   sync_qwen4_tree.sh [--ref COMMIT] [--dest DIR] [--dry-run] [<ssh-target>]
#   sync_qwen4_tree.sh [--ref COMMIT] --local DIR [--dry-run]
#
#   --ref COMMIT      the commit to archive (default HEAD; the resolved SHA lands
#                     in the tree's .deployed-commit)
#   --dest DIR        remote tree path (default ~/slotstream-amd/qwen4-front/tree;
#                     the leading ~ expands on the host)
#   --local DIR       deploy into the local directory DIR instead of over ssh
#                     (mutually exclusive with --dest)
#   <ssh-target>      [user@]host of the AMD host; falls back to $AMD_HOST; with
#                     neither, the script refuses rather than guess a host
#
# .deployed-commit carries `commit=<sha>` and `tar_sha256=<hex>`. The tar is
# hashed locally and the hash is verified on the receiving side before anything
# is extracted: a mismatched byte stream never reaches the tree swap.
set -u

PROG="sync_qwen4_tree.sh"
DEFAULT_DEST='~/slotstream-amd/qwen4-front/tree'
REF="HEAD"
DEST=""
LOCAL_DEST=""
TARGET=""
DRY_RUN=0

die() {  # die <rc> <message>
  printf '%s: %s\n' "$PROG" "$2" >&2
  exit "$1"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --ref)
      [ $# -ge 2 ] || die 2 "--ref needs a value"
      REF="$2"; shift 2 ;;
    --dest)
      [ $# -ge 2 ] || die 2 "--dest needs a value"
      DEST="$2"; shift 2 ;;
    --local)
      [ $# -ge 2 ] || die 2 "--local needs a value"
      LOCAL_DEST="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -*)
      die 2 "unknown flag $1" ;;
    *)
      [ -z "$TARGET" ] || die 2 "one ssh target only"
      TARGET="$1"; shift ;;
  esac
done

[ -z "$DEST" ] || [ -z "$LOCAL_DEST" ] \
  || die 2 "choose one destination: --dest for a remote path, --local for a local tree"

MODE=remote
if [ -n "$LOCAL_DEST" ]; then
  MODE=local
  DEST="$LOCAL_DEST"
fi
[ -n "$DEST" ] || DEST="$DEFAULT_DEST"

if [ "$MODE" = remote ] && [ -z "$TARGET" ]; then
  TARGET="${AMD_HOST:-}"
fi
if [ "$MODE" = remote ] && [ -z "$TARGET" ]; then
  die 2 "no ssh target: pass one as the positional argument or set AMD_HOST"
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(git -C "$SCRIPT_DIR/../.." rev-parse --show-toplevel 2>/dev/null) \
  || REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
[ -n "$REPO_ROOT" ] \
  || die 2 "cannot locate the slotstream-spark repository (git archive needs it)"
SHA=$(git -C "$REPO_ROOT" rev-parse --verify "${REF}^{commit}") \
  || die 2 "not a commit: $REF"

sha_of() {  # sha_of <file> -> hex digest (Linux sha256sum or macOS shasum)
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

# The deploy body runs verbatim on the receiving side (locally or over ssh with
# bash -s): verify the tar hash, extract into a sibling staging dir, stamp
# .deployed-commit, swap. The parent of the tree only ever sees tree, staging
# and old copies - sibling state never moves.
DEPLOY_BODY=$(cat <<'BODY'
set -u
sha=$1; hex=$2; dest=$3; tar_file=$4
rc=0
fail() { echo "sync_qwen4_tree: $*" >&2; rc=1; }
sha_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}
actual=$(sha_of "$tar_file") || { fail "cannot hash $tar_file"; exit 1; }
if [ "$actual" != "$hex" ]; then
  fail "tar sha256 mismatch: expected $hex, got $actual; refusing to extract"
  exit 3
fi
parent=$(dirname "$dest")
mkdir -p "$parent" || { fail "cannot create $parent"; exit 2; }
staging="$parent/.tree-staging-$$"
old="$parent/.tree-old-$$"
cleanup() { rm -rf "$staging" "$old" "$tar_file"; }
trap cleanup EXIT
rm -rf "$staging" "$old"
mkdir "$staging" || { fail "cannot stage into $staging"; exit 2; }
tar -xf "$tar_file" -C "$staging" || { fail "tar extraction failed"; exit 2; }
rm -f "$tar_file"
printf 'commit=%s\ntar_sha256=%s\n' "$sha" "$hex" > "$staging/.deployed-commit"
if [ -d "$dest" ]; then
  mv "$dest" "$old" || { fail "cannot move the old tree aside"; exit 2; }
fi
if mv "$staging" "$dest"; then
  echo "sync_qwen4_tree: deployed $sha to $dest"
else
  if [ -d "$old" ]; then mv "$old" "$dest"; fi
  fail "swap failed; the previous tree is back in place"
  exit 2
fi
exit 0
BODY
)

TAR_FILE=$(mktemp "${TMPDIR:-/tmp}/qwen4-tree.XXXXXX")
git -C "$REPO_ROOT" archive --format=tar "$SHA" > "$TAR_FILE" \
  || die 2 "git archive failed for $SHA"
HEX=$(sha_of "$TAR_FILE") || die 2 "cannot hash the archive"
TAR_BYTES=$(wc -c < "$TAR_FILE" | tr -d ' ')

if [ "$DRY_RUN" -eq 1 ]; then
  rm -f "$TAR_FILE"
  echo "sync_qwen4_tree (dry-run): ref=$REF sha=$SHA"
  echo "sync_qwen4_tree (dry-run): mode=$MODE target=${TARGET:-none} dest=$DEST"
  echo "sync_qwen4_tree (dry-run): tar bytes=$TAR_BYTES sha256=$HEX"
  echo "sync_qwen4_tree (dry-run): would verify the hash on the receiving side, extract into a sibling staging dir and swap $DEST"
  exit 0
fi

if [ "$MODE" = local ]; then
  printf '%s\n' "$DEPLOY_BODY" | bash -s -- "$SHA" "$HEX" "$DEST" "$TAR_FILE"
  exit $?
fi

# remote mode: stream the tar, then run the same deploy body on the host with
# the hash as an argument (bash -s keeps stdin for the script, not the tar).
REMOTE_TAR=$(ssh "$TARGET" 'mktemp /tmp/qwen4-tree.XXXXXX') \
  || die 2 "cannot reach $TARGET"
if ! git -C "$REPO_ROOT" archive --format=tar "$SHA" | ssh "$TARGET" "cat > '$REMOTE_TAR'"; then
  ssh "$TARGET" "rm -f '$REMOTE_TAR'" 2>/dev/null || true
  die 2 "tar stream to $TARGET failed"
fi
printf '%s\n' "$DEPLOY_BODY" | ssh "$TARGET" bash -s -- "$SHA" "$HEX" "$DEST" "$REMOTE_TAR"
exit $?
