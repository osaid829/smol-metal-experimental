#!/usr/bin/env python3
# R04-B Acceptance Tests - B02 Balanced Brackets
# These tests are prepared BEFORE model-generated solutions are requested.

import sys
import importlib.util

def load_module(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_balanced_brackets(solution_path):
    mod = load_module(solution_path)
    fn = getattr(mod, "is_balanced", None)
    assert fn is not None, "is_balanced function not found"

    test_cases = [
        ("empty_string", "", True),
        ("simple_parens", "()", True),
        ("nested_brackets", "{[]}", True),
        ("mixed_balanced", "({[]})", True),
        ("interleaved_wrong", "([)]", False),
        ("unclosed", "(((", False),
        ("unopened", ")))", False),
        ("single_close", ")", False),
        ("single_open", "(", False),
        ("wrong_close", "(]", False),
        ("complex_balanced", "[({})](())", True),
        ("complex_wrong", "[({)]", False),
        ("angle_brackets", "<>[]{}()", True),
        ("deeply_nested", "((((()))))", True),
        ("empty_pairs_first", "()[]{}", True),
        ("no_brackets", "hello world", True),
    ]

    results = []
    for name, s, expected in test_cases:
        r = fn(s)
        ok = (r == expected)
        results.append((name, ok, r, expected))

    passed = sum(1 for _, ok, _, _ in results if ok)
    total = len(results)
    return passed, total, results

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_b02.py <solution_path>")
        sys.exit(1)
    passed, total, results = test_balanced_brackets(sys.argv[1])
    print(f"B02 Balanced Brackets: {passed}/{total} passed")
    for name, ok, got, expected in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status} (got={got}, expected={expected})")
