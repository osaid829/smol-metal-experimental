#!/usr/bin/env python3
# R04-B Acceptance Tests - B05 Multi-Function Repair
# Tests that two interacting defects are fixed in the solution.

import sys
import importlib.util

def load_module(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_multi_repair(solution_path):
    mod = load_module(solution_path)

    # Try common function names for two functions
    fn1 = None
    fn2 = None
    for name in ["compute_area", "area", "rect_area"]:
        if hasattr(mod, name):
            fn1 = getattr(mod, name)
            break
    for name in ["compute_perimeter", "perimeter", "rect_perimeter"]:
        if hasattr(mod, name):
            fn2 = getattr(mod, name)
            break

    if fn1 is None or fn2 is None:
        # Try generic names
        funcs = [name for name in dir(mod) if not name.startswith("_")]
        if len(funcs) >= 2:
            fn1 = getattr(mod, funcs[0])
            fn2 = getattr(mod, funcs[1])

    assert fn1 is not None, "First function not found"
    assert fn2 is not None, "Second function not found"

    results = []

    # Function 1: area of rectangle = width * height
    r = fn1(3, 4)
    results.append(("area_3x4", r == 12, r))

    r = fn1(0, 5)
    results.append(("area_zero_width", r == 0, r))

    r = fn1(5, 0)
    results.append(("area_zero_height", r == 0, r))

    r = fn1(10, 10)
    results.append(("area_square", r == 100, r))

    # Function 2: perimeter of rectangle = 2 * (width + height)
    r = fn2(3, 4)
    results.append(("perimeter_3x4", r == 14, r))

    r = fn2(0, 5)
    results.append(("perimeter_zero_width", r == 10, r))

    r = fn2(5, 0)
    results.append(("perimeter_zero_height", r == 10, r))

    r = fn2(10, 10)
    results.append(("perimeter_square", r == 40, r))

    # Interacting: area and perimeter should be consistent
    w, h = 7, 3
    area = fn1(w, h)
    peri = fn2(w, h)
    # For a 7x3 rectangle: area=21, perimeter=20
    results.append(("consistency", area == 21 and peri == 20, f"area={area}, peri={peri}"))

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    return passed, total, results

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_b05.py <solution_path>")
        sys.exit(1)
    passed, total, results = test_multi_repair(sys.argv[1])
    print(f"B05 Multi-Function Repair: {passed}/{total} passed")
    for name, ok, val in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status} ({val})")
