"""
tests/run_tests_v4.py
---------------------
CrisisLens Phase 4 — standalone test runner (no pytest required).

Usage:
    python tests/run_tests_v4.py
    python tests/run_tests_v4.py --verbose
    python tests/run_tests_v4.py --skip_faiss   # skip FAISS-dependent tests

This runner imports test classes from test_clustering.py and executes every
method that starts with 'test_'.  It uses only stdlib (unittest, argparse).
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _check_faiss() -> bool:
    try:
        import faiss  # noqa: F401
        return True
    except ImportError:
        return False


def _run_tests(
    verbose: bool = False,
    skip_faiss: bool = False,
) -> Tuple[int, int, List[str]]:
    """
    Run all test_* methods in test_clustering.py.

    Returns
    -------
    (n_passed, n_failed, failure_messages)
    """
    # Import test module
    import tests.test_clustering as tc  # type: ignore

    faiss_ok = _check_faiss()
    if not faiss_ok:
        print("  ⚠  faiss-cpu not installed — FAISS-dependent tests will be skipped.")

    test_classes = [
        tc.TestCrisisEmbedder,
        tc.TestDuplicateHelpers,
        tc.TestL2Normalise,
        tc.TestSaveClusteringResults,
        tc.TestIntegrationSmoke,
    ]
    if faiss_ok and not skip_faiss:
        test_classes += [tc.TestFaissIndex, tc.TestDuplicateDetector]

    passed, failed = 0, 0
    failures: List[str] = []

    class _FakeTmpPath:
        """Minimal tmp_path fixture replacement."""
        def __init__(self):
            import tempfile
            self._d = tempfile.mkdtemp()
            self._p = Path(self._d)
        def __truediv__(self, other):
            return self._p / other
        def __str__(self):
            return str(self._p)

    for cls in test_classes:
        obj = cls()
        methods = [m for m in dir(obj) if m.startswith("test_")]
        for method_name in methods:
            method = getattr(obj, method_name)
            # Detect if the method needs tmp_path fixture
            import inspect
            sig = inspect.signature(method)
            needs_tmp = "tmp_path" in sig.parameters

            label = f"{cls.__name__}.{method_name}"
            try:
                if needs_tmp:
                    method(tmp_path=_FakeTmpPath())
                else:
                    method()
                passed += 1
                if verbose:
                    print(f"  ✓  {label}")
            except Exception as exc:
                failed += 1
                msg = f"  ✗  {label}\n     {type(exc).__name__}: {exc}"
                failures.append(msg)
                if verbose:
                    print(msg)
                    traceback.print_exc()

    return passed, failed, failures


def main() -> None:
    p = argparse.ArgumentParser(description="CrisisLens Phase 4 test runner")
    p.add_argument("--verbose",     action="store_true")
    p.add_argument("--skip_faiss",  action="store_true")
    args = p.parse_args()

    print("=" * 60)
    print("CrisisLens Phase 4 — Test Suite")
    print("=" * 60)

    n_passed, n_failed, failures = _run_tests(
        verbose=args.verbose,
        skip_faiss=args.skip_faiss,
    )

    if failures and not args.verbose:
        print("\nFailures:")
        for f in failures:
            print(f)

    print(f"\nResults: {n_passed} passed, {n_failed} failed")
    sys.exit(0 if n_failed == 0 else 1)


if __name__ == "__main__":
    main()
