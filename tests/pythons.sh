#!/bin/sh
# Builds the one abi3 wheel and runs the tests with it on every supported Python. Needs uv.
#
#   tests/pythons.sh           our own tests
#   tests/pythons.sh --numpy   NumPy's test suite too (minutes per version)
set -eu
cd "$(dirname "$0")/.."
out=$PWD/target/pythons
rm -rf "$out/wheel"
.venv/bin/maturin build --release --quiet -o "$out/wheel"
status=0
for version in 3.12 3.13 3.14 3.15; do
    python=$out/$version/bin/python
    [ -x "$python" ] || uv venv -q -p "$version" "$out/$version"
    uv pip install -q -p "$python" pytest hypothesis pandas scipy matplotlib scikit-learn
    uv pip install -q -p "$python" --reinstall-package numers "$out"/wheel/*.whl
    "$python" -c "import sys, numpy, numers; print('==', sys.version.split()[0], 'NumPy', numpy.__version__, numers.__file__)"
    "$python" -m pytest -q -p no:cacheprovider tests || status=1
    if [ "${1:-}" = --numpy ]; then "$python" tests/numpy_suite.py || status=1; fi
done
exit $status
