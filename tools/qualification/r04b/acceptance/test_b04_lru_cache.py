#!/usr/bin/env python3
# R04-B Acceptance Tests - B04 LRU Cache
# Tests LRUCache class with get, put, update and eviction.

import sys
import importlib.util

def load_module(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_lru_cache(solution_path):
    mod = load_module(solution_path)

    # Try common class names
    cls = None
    for name in ["LRUCache", "LRU", "Cache"]:
        if hasattr(mod, name):
            cls = getattr(mod, name)
            break
    assert cls is not None, "LRUCache class not found"

    results = []

    # Basic put and get
    cache = cls(2)
    cache.put("a", 1)
    cache.put("b", 2)
    r = cache.get("a")
    results.append(("basic_get", r == 1, r))

    # Get missing key
    r = cache.get("c")
    results.append(("get_missing", r == -1, r))

    # Update existing key
    cache.put("a", 10)
    r = cache.get("a")
    results.append(("update_key", r == 10, r))

    # Eviction: capacity 2, insert a, b, then c -> evicts a (LRU)
    cache = cls(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")  # a is now most recently used
    cache.put("c", 3)  # b should be evicted
    r = cache.get("b")
    results.append(("eviction_lru", r == -1, r))
    r = cache.get("a")
    results.append(("eviction_keeps_mru", r == 1, r))
    r = cache.get("c")
    results.append(("eviction_new_key", r == 3, r))

    # Access updates recency
    cache = cls(2)
    cache.put("x", 10)
    cache.put("y", 20)
    cache.get("x")  # x is MRU
    cache.put("z", 30)  # y should be evicted
    r = cache.get("y")
    results.append(("recency_update", r == -1, r))

    # Capacity 1
    cache = cls(1)
    cache.put("only", 42)
    r = cache.get("only")
    results.append(("capacity_one", r == 42, r))
    cache.put("new", 99)
    r = cache.get("only")
    results.append(("capacity_one_evict", r == -1, r))
    r = cache.get("new")
    results.append(("capacity_one_new", r == 99, r))

    # Overwrite existing key doesn't increase size
    cache = cls(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 10)  # overwrite, size stays 2
    cache.put("c", 3)  # b should be evicted (a was just updated, so b is LRU)
    r = cache.get("b")
    results.append(("overwrite_no_evict", r == -1, r))
    r = cache.get("a")
    results.append(("overwrite_kept", r == 10, r))

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    return passed, total, results

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_b04.py <solution_path>")
        sys.exit(1)
    passed, total, results = test_lru_cache(sys.argv[1])
    print(f"B04 LRU Cache: {passed}/{total} passed")
    for name, ok, val in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status} (returned {val})")
