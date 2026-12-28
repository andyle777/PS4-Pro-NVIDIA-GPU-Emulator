#!/usr/bin/env python3
"""Run the whole suite: every tests/test_*.py, every test_* function."""
import importlib.util
import pathlib
import sys
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).parent))

failures = 0
total = 0
for path in sorted(pathlib.Path(__file__).parent.glob("tests/test_*.py")):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in sorted(dir(mod)):
        if name.startswith("test_"):
            total += 1
            try:
                getattr(mod, name)()
                print(f"PASS {path.stem}.{name}")
            except Exception:
                failures += 1
                print(f"FAIL {path.stem}.{name}")
                traceback.print_exc()
print(f"\n{total - failures}/{total} passed")
sys.exit(1 if failures else 0)
