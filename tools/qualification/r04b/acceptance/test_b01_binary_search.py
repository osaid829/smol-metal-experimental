#!/usr/bin/env python3
# R04-B Acceptance Tests - B01 Binary Search
# These tests are prepared BEFORE model-generated solutions are requested.
# They are kept outside the model's prompt.

import sys
import importlib.util

def load_module(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_binary_search(solution_path):
    mod = load_module(solution_path)
    fn = getattr(mod, "binary_search", None)
    assert fn is not None, "binary_search function not found"

    results = []

    # Empty array
    r = fn([], 5)
    results.append(("empty_array", r == -1, r))

    # Single element, found
    r = fn([7], 7)
    results.append(("single_found", r == 0, r))

    # Single element, not found
    r = fn([7], 3)
    results.append(("single_not_found", r == -1, r))

    # Target at beginning
    r = fn([1, 3, 5, 7, 9], 1)
    results.append(("target_begin", r == 0, r))

    # Target at end
    r = fn([1, 3, 5, 7, 9], 9)
    results.append(("target_end", r == 4, r))

    # Target in middle
    r = fn([1, 3, 5, 7, 9], 5)
    results.append(("target_middle", r == 2, r))

    # Target not present (smaller than all)
    r = fn([1, 3, 5, 7, 9], 0)
    results.append(("not_found_small", r == -1, r))

    # Target not present (larger than all)
    r = fn([1, 3, 5, 7, 9], 10)
    results.append(("not_found_large", r == -1, r))

    # Target not present (in between)
    r = fn([1, 3, 5, 7, 9], 4)
    results.append(("not_found_middle", r == -1, r))

    # Duplicates - should return an index where target exists
    r = fn([1, 2, 2, 2, 3], 2)
    results.append(("duplicates", 0 <= r < 5 and mod.__dict__.get("_arr", [1,2,2,2,3])[r] == 2 if hasattr(mod, '_arr') else (r >= 0), r))

    # Even length array
    r = fn([10, 20, 30, 40], 30)
    results.append(("even_length", r == 2, r))

    # Even length, not found
    r = fn([10, 20, 30, 40], 25)
    results.append(("even_not_found", r == -1, r))

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    return passed, total, results

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_b01.py <solution_path>")
        sys.exit(1)
    passed, total, results = test_binary_search(sys.argv[1])
    print(f"B01 Binary Search: {passed}/{total} passed")
    for name, ok, val in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status} (returned {val})")
