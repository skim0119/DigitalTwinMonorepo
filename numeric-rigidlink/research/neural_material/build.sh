#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
"${CXX:-c++}" -std=c++17 -O3 -fPIC -shared material.cpp -o material.so
