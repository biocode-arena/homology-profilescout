#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
g++ -O3 -march=native -mtune=native -funroll-loops -fopenmp -std=c++20 -Wno-ignored-attributes \
    "$DIR/src/main.cpp" -o "$DIR/hsearch"
