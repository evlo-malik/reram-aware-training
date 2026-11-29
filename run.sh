#!/bin/sh
set -eu

# On macOS the AIHWKit wheel and PyTorch can resolve different OpenMP libraries.
# Select PyTorch's copy so the simulator loads a single OpenMP runtime.
if [ "$(uname -s)" = Darwin ]; then
    torch_lib=$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent / "lib")')
    export DYLD_LIBRARY_PATH="$torch_lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=2
exec python "$(dirname "$0")/benchmark.py" "$@"
