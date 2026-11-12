#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x "$DIR/hsearch" ]; then
    "$DIR/build.sh" >&2
fi
exec "$DIR/hsearch" "$@"
