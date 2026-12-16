"""Runs NumPy's own tests with `numers` in place of `numpy` and shows what breaks only with numers.

Failures listed in numpy_suite_known.txt are known differences; anything else is a bug.

    python tests/numpy_suite.py [module ...]      e.g. test_umath test_numeric
"""

import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy

MODULES = ["test_numeric", "test_umath", "test_ufunc", "test_multiarray", "test_indexing", "test_shape_base",
           "test_function_base", "test_einsum", "test_nep50_promotions", "test_item_selection", "test_errstate",
           "test_array_coercion", "test_half", "test_scalarmath", "test_linalg", "test_twodim_base", "test_index_tricks"]


def run(root, paths):
    report = root / "report.xml"
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "--continue-on-collection-errors", "-p", "no:cacheprovider", "-p", "no:randomly",
                           f"--junitxml={report}", "-o", "junit_family=xunit1", *map(str, paths)], cwd=root, capture_output=True, text=True)
    if not report.exists():
        sys.exit(f"pytest in {root.name} left no report (exit {done.returncode}):\n{done.stdout[-3000:]}{done.stderr[-3000:]}")
    results = {}
    for case in ET.parse(report).iter("testcase"):
        bad = case.find("failure") if case.find("failure") is not None else case.find("error")
        skipped = case.find("skipped") is not None
        results[f"{case.get('classname')}::{case.get('name')}"] = "skip" if skipped else "ok" if bad is None else (bad.get("message") or "")[:200]
    return results


def main():
    wanted = sys.argv[1:] or MODULES
    source = pathlib.Path(numpy.__file__).parent
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for swap in (False, True):
            root = pathlib.Path(tmp, "numers" if swap else "numpy")
            paths = []
            for tests in source.rglob("tests"):
                files = [f for f in tests.glob("test_*.py") if f.stem in wanted]
                if not files:
                    continue
                target = root / "suite" / tests.parent.name
                shutil.copytree(tests, target, dirs_exist_ok=True)
                for f in files:
                    path = target / f.name
                    if swap:
                        text = path.read_text()
                        text = re.sub(r"^(\s*)import numpy as np$", r"\1import numers as np", text, flags=re.M)
                        text = re.sub(r"^(\s*)from numpy(\.(?:linalg|lib|fft|random)[\w.]*)? import", r"\1from numers\2 import", text, flags=re.M)
                        path.write_text(text)
                    paths.append(path)
            results.append(run(root, paths))
    base, ours = results
    broken = {k: v for k, v in ours.items() if v not in ("ok", "skip") and base.get(k) == "ok"}
    missing = [k for k, v in base.items() if v == "ok" and k not in ours]
    lines = pathlib.Path(__file__).with_name("numpy_suite_known.txt").read_text().splitlines()
    known = {line for line in lines if line and not line.startswith("#")}
    new = {k: v for k, v in broken.items() if k not in known}
    for k, v in new.items():
        print(f"{k}\n    {v.splitlines()[0] if v else ''}")
    for k in sorted(known & ours.keys() - broken.keys()):
        print(f"{k}\n    passes now, remove it from numpy_suite_known.txt")
    print(f"NumPy itself passes {sum(v == 'ok' for v in base.values())} tests. With numers {len(broken)} of them fail: "
          f"{len(broken) - len(new)} known, {len(new)} new. {len(missing)} did not run.")
    sys.exit(bool(new or missing))


if __name__ == "__main__":
    main()
