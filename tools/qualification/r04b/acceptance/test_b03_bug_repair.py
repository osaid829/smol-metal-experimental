#!/usr/bin/env python3
# R04-B Acceptance Tests - B03 Bug Repair
# Tests that buggy code with off-by-one and boundary errors is correctly fixed.
# The solution should contain a fixed version of the buggy function.

import sys
import importlib.util

def load_module(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_bug_repair(solution_path):
    mod = load_module(solution_path)

    # The buggy function: find_first_ge - find first index where arr[i] >= target
    # Buggy version likely has off-by-one errors
    fn = getattr(mod, "find_first_ge", None)
    assert fn is not None, "find_first_ge function not found"

    results = []

    # Exact match at beginning
    r = fn([1, 3, 5, 7], 1)
    results.append(("exact_begin", r == 0, r))

    # Exact match in middle
    r = fn([1, 3, 5, 7], 5)
    results.append(("exact_middle", r == 2, r))

    # Exact match at end
    r = fn([1, 3, 5, 7], 7)
    results.append(("exact_end", r == 3, r))

    # First element greater than target
    r = fn([1, 3, 5, 7], 2)
    results.append(("first_ge", r == 1, r))

    # Target greater than all elements
    r = fn([1, 3, 5, 7], 10)
    results.append(("greater_than_all", r == -1, r))

    # Empty array
    r = fn([], 5)
    results.append(("empty", r == -1, r))

    # Single element equal
    r = fn([5], 5)
    results.append(("single_equal", r == 0, r))

    # Single element greater
    r = fn([5], 3)
    results.append(("single_greater", r == 0, r))

    # Single element smaller
    r = fn([5], 7)
    results.append(("single_smaller", r == -1, r))

    # Duplicate values - first occurrence
    r = fn([2, 2, 2, 3], 2)
    results.append(("duplicates_first", r == 0, r))

    # All elements less than target
    r = fn([1, 2, 3], 5)
    results.append(("all_less", r == -1, r))

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    return passed, total, results

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_b03.py <solution_path>")
        sys.exit(1)
    passed, total, results = test_bug_repair(sys.argv[1])
    print(f"B03 Bug Repair: {passed}/{total} passed")
    for name, ok, val in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status} (returned {val})")
