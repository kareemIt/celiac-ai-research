#!/bin/bash
# Run their pickle with: no network, the Windows filesystem (project and user files) masked, a
# private process table and a private mount namespace. Unprivileged user namespaces, no root.
SB="$HOME/wichka_sb"
exec unshare --user --map-root-user --net --mount --pid --fork --mount-proc bash -c '
  SB="$1"
  mount --bind "$SB/empty" /mnt 2>/dev/null || echo "WARN: could not mask /mnt" >&2
  echo "network interfaces visible:"; ip -o link show 2>/dev/null | sed "s/^/    /" || true
  echo "can the project be read?  $(ls "/mnt/c/Users/karee/celiac cure" 2>&1 | head -1)"
  echo "can we reach the network? $(timeout 5 getent hosts pypi.org >/dev/null 2>&1 && echo YES || echo no)"
  echo
  cd "$SB" && exec "$SB/venv/bin/python" "$SB/score.py" "$SB"
' _ "$SB"
