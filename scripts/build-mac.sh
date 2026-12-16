#!/bin/sh
set -eu
export PYINSTALLER_CONFIG_DIR="$PWD/.pyinstaller"
npm run build
mkdir -p build
# Record the trusted local MLX interpreter in the signed build. No global install.
set -- --add-data "larpy/mlx_worker.py:larpy" --add-data "larpy/qwen35.py:larpy" --add-data "larpy/qwen8.py:larpy"
if [ "${LARPY_PORTABLE_BUILD:-0}" != 1 ] && [ -x .mlx-env/bin/python ]; then
  printf '%s\n' "$PWD/.mlx-env/bin/python" > build/mlx-python.txt
  set -- "$@" --add-data "build/mlx-python.txt:larpy"
fi
.venv/bin/python -m PyInstaller --noconfirm --distpath "${LARPY_DIST:-dist}" --windowed --name Larpy --icon ui/Larpy.icns --osx-bundle-identifier dev.larpy.desktop --add-data "larpy/ui:larpy/ui" --paths . "$@" scripts/desktop.py
