#!/bin/bash
# Stop only what up.sh started (by pid file).
cd "$(dirname "$0")"
for f in data/pids/*.pid; do [ -f "$f" ] || continue; n=$(basename $f .pid); kill $(cat $f) 2>/dev/null && echo "stopped $n"; rm -f $f; done
