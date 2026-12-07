#!/bin/sh
# Move the port onto a new upstream release: ./rebase.sh v1.28
# On conflicts, resolve them in work/port, run "git rebase --continue",
# then run ./test.sh and ./export.sh.
. "$(dirname "$0")/common.sh"

NEW=$1
[ -n "$NEW" ] || { echo "usage: $0 <upstream tag>"; exit 2; }
[ -d "$PORT" ] || "$HERE/setup.sh"

git -C "$UPSTREAM" fetch -q --tags
git -C "$UPSTREAM" checkout -q "$NEW"
git -C "$PORT" fetch -q --tags origin
git -C "$PORT" checkout -q gdeflate
git -C "$PORT" -c user.name=port -c user.email=port@localhost rebase --onto "$NEW" "$BASE" gdeflate

echo "rebased onto $NEW; next: ./test.sh && ./export.sh"
