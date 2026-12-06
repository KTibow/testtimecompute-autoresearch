#!/bin/sh
# Build the bastion daemon. Produces ./bastiond (reads a capsule from stdin).
set -e
cd "$(dirname "$0")"
gcc -O2 -Wall -o bastiond src/main.c src/util.c src/store.c src/auth.c src/blob.c
echo "built ./bastiond"
