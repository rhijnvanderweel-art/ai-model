#!/bin/sh
# Start Muse on a Mac or Linux PC:  ./start.sh   (add --help to see the options)
cd "$(dirname "$0")" || exit 1
if command -v python3 >/dev/null 2>&1; then
  PY=python3
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  echo "Muse needs Python 3. Get it from https://www.python.org/downloads/"
  exit 1
fi
exec "$PY" start.py "$@"
