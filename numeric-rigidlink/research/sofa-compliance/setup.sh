#!/bin/bash
# Run in this directory on Apple Silicon. Keep all runtime files local.
set -eu
test "$(uname -sm)" = "Darwin arm64"
mkdir -p build
export UV_CACHE_DIR="$PWD/build/cache" UV_PYTHON_INSTALL_DIR="$PWD/build/python"
if [ ! -f build/sofa.zip ]; then
  curl -fLsS https://github.com/sofa-framework/sofa/releases/download/v26.06.00/SOFA_v26.06.00_MacOS.zip -o build/sofa.zip
fi
echo "23406dc6b520beee015aa2f2497f9d83d89cb03a3765f3b107e36d84c7db472e  build/sofa.zip" | shasum -a 256 -c -
unzip -oq build/sofa.zip -d build
uv python install 3.12.12 --no-bin
if [ ! -x build/env/bin/python ]; then
  uv venv --python "$UV_PYTHON_INSTALL_DIR/cpython-3.12.12-macos-aarch64-none/bin/python3.12" build/env
fi
uv pip install --python build/env/bin/python numpy==1.26.4 scipy==1.17.1
mkdir -p build/Python.framework/Versions/3.12
ln -sf "$UV_PYTHON_INSTALL_DIR/cpython-3.12.12-macos-aarch64-none/lib/libpython3.12.dylib" build/Python.framework/Versions/3.12/Python
