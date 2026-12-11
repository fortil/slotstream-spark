#!/usr/bin/env bash
# Link, verify and enable the on-demand Qwen4 user units on the AMD host.
#
#   install_qwen4_units.sh [--tree DIR] [--unit-dir DIR] [--no-start] [--check] [--dry-run]
#
#   --tree DIR     the deployed durable tree carrying deploy/ (default
#                  $HOME/slotstream-amd/qwen4-front/tree)
#   --unit-dir DIR the systemd user unit directory (default
#                  $HOME/.config/systemd/user)
#   --no-start     link and enable, but do not start guardian or the timer
#   --check        read-only verification, mirroring tools/spark/check_units.sh
#   --dry-run      print the install actions without touching anything
#
# Boot persistence lands ONLY on slotstream-qwen4-guardian.service and
# slotstream-qwen4-reposo.timer. slotstream-qwen4-front.service is linked for
# systemd-analyze but never enabled at boot: the guardian wakes it on demand
# and the reposo timer clean-stops it. Linger must be yes or nothing is
# enabled (the units would die with the session).
set -u

PROG="install_qwen4_units.sh"
FRONT=slotstream-qwen4-front.service
GUARDIAN=slotstream-qwen4-guardian.service
REPOSO=slotstream-qwen4-reposo.service
TIMER=slotstream-qwen4-reposo.timer
ALL_UNITS="$FRONT $GUARDIAN $REPOSO $TIMER"
ENABLE_SET="$GUARDIAN $TIMER"

TREE="$HOME/slotstream-amd/qwen4-front/tree"
UNIT_DIR="$HOME/.config/systemd/user"
NO_START=0
CHECK=0
DRY_RUN=0

die() {  # die <rc> <message>
  printf '%s: %s\n' "$PROG" "$2" >&2
  exit "$1"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --tree)
      [ $# -ge 2 ] || die 2 "--tree needs a value"
      TREE="$2"; shift 2 ;;
    --unit-dir)
      [ $# -ge 2 ] || die 2 "--unit-dir needs a value"
      UNIT_DIR="$2"; shift 2 ;;
    --no-start)
      NO_START=1; shift ;;
    --check)
      CHECK=1; shift ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    *)
      die 2 "unknown argument $1" ;;
  esac
done

DEPLOY_DIR="$TREE/deploy"
missing=""
for u in $ALL_UNITS; do
  [ -f "$DEPLOY_DIR/$u" ] || missing="$missing $u"
done
if [ -n "$missing" ]; then
  die 2 "missing unit files under $DEPLOY_DIR:$missing (sync the tree first)"
fi

rc=0
fail() { printf 'FAIL: %s\n' "$*" >&2; rc=1; }

verify_units() {
  # shellcheck disable=SC2086
  systemd-analyze --user verify "$DEPLOY_DIR/$FRONT" "$DEPLOY_DIR/$GUARDIAN" \
    "$DEPLOY_DIR/$REPOSO" "$DEPLOY_DIR/$TIMER"
}

linger_line() {
  loginctl show-user "$(id -un)" --property=Linger 2>/dev/null | tr -d ' ' || true
}

if [ "$CHECK" -eq 1 ]; then
  for u in $ALL_UNITS; do
    link_target=$(readlink "$UNIT_DIR/$u" 2>/dev/null || true)
    if [ "$link_target" = "$DEPLOY_DIR/$u" ]; then
      echo "link: $u -> $link_target"
    else
      fail "$u is not linked to $DEPLOY_DIR/$u (found: ${link_target:-nothing})"
    fi
  done
  if verify_units; then
    echo "verify: ok"
  else
    fail "systemd-analyze verify rejected the units"
  fi
  linger=$(linger_line)
  echo "$linger"
  [ "$linger" = "Linger=yes" ] || fail "linger is not yes"
  for u in $ENABLE_SET; do
    state=$(systemctl --user is-enabled "$u" 2>/dev/null || true)
    if [ "$state" = "enabled" ]; then
      echo "enabled: $u"
    else
      fail "$u is not enabled at boot (state: ${state:-unknown})"
    fi
  done
  state=$(systemctl --user is-enabled "$FRONT" 2>/dev/null || true)
  if [ "$state" = "enabled" ]; then
    fail "$FRONT is enabled at boot; boot persistence belongs to guardian and timer only"
  else
    echo "front at boot: $state (never enabled)"
  fi
  if [ "$rc" -eq 0 ]; then
    echo "install_qwen4_units: check ok"
  fi
  exit "$rc"
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "install_qwen4_units (dry-run): tree=$TREE unit_dir=$UNIT_DIR"
  for u in $ALL_UNITS; do
    echo "install_qwen4_units (dry-run): ln -sfn $DEPLOY_DIR/$u $UNIT_DIR/$u"
  done
  echo "install_qwen4_units (dry-run): systemctl --user daemon-reload"
  echo "install_qwen4_units (dry-run): systemd-analyze --user verify <the four units>"
  echo "install_qwen4_units (dry-run): require Linger=yes"
  echo "install_qwen4_units (dry-run): systemctl --user enable $ENABLE_SET (never $FRONT)"
  if [ "$NO_START" -eq 0 ]; then
    echo "install_qwen4_units (dry-run): systemctl --user start $ENABLE_SET"
  fi
  exit 0
fi

mkdir -p "$UNIT_DIR" || die 2 "cannot create $UNIT_DIR"
for u in $ALL_UNITS; do
  ln -sfn "$DEPLOY_DIR/$u" "$UNIT_DIR/$u" || die 2 "cannot link $u"
  echo "link: $u -> $DEPLOY_DIR/$u"
done
systemctl --user daemon-reload || die 2 "daemon-reload failed"
echo "daemon-reload: ok"
if verify_units; then
  echo "verify: ok"
else
  die 2 "systemd-analyze verify rejected the units; nothing enabled"
fi
linger=$(linger_line)
echo "$linger"
if [ "$linger" != "Linger=yes" ]; then
  die 2 "linger is not yes: the units would die with the session; nothing enabled"
fi
systemctl --user enable $ENABLE_SET || die 2 "enable $ENABLE_SET failed"
echo "enabled: $ENABLE_SET (never $FRONT)"
# the front carries no [Install] section, so it can never be boot-enabled; a
# disable call here would be worse than a no-op: systemd 259 removes the
# unit-dir symlink of a linked unit on disable, which flips the front to
# not-found and kills the guardian wake path. Stale enablement from an older
# install is cleaned by unlinking only wants-dir links, never via disable.
for wants in "$UNIT_DIR/default.target.wants" "$UNIT_DIR/multi-user.target.wants"; do
  rm -f "$wants/$FRONT" 2>/dev/null || true
done
if [ "$NO_START" -eq 0 ]; then
  systemctl --user start $ENABLE_SET || die 2 "start $ENABLE_SET failed"
  echo "started: $ENABLE_SET"
fi
