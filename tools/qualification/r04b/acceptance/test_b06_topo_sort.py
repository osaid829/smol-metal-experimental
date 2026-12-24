#!/usr/bin/env python3
# R04-B Acceptance Tests - B06 Topological Sorting
# Tests topological sort with disconnected graphs and cycle detection.

import sys
import importlib.util

def load_module(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def is_valid_topo(nodes, edges, order):
    """Check if order is a valid topological sort."""
    if order is None:
        return False
    if len(order) != len(nodes):
        return False
    if set(order) != set(nodes):
        return False
    pos = {node: i for i, node in enumerate(order)}
    for u, v in edges:
        if pos[u] >= pos[v]:
            return False
    return True

def test_topo_sort(solution_path):
    mod = load_module(solution_path)

    fn = None
    for name in ["topo_sort", "topological_sort", "toposort"]:
        if hasattr(mod, name):
            fn = getattr(mod, name)
            break
    assert fn is not None, "topo_sort function not found"

    results = []

    # Simple linear graph: 0 -> 1 -> 2
    nodes = [0, 1, 2]
    edges = [(0, 1), (1, 2)]
    r = fn(nodes, edges)
    results.append(("linear", is_valid_topo(nodes, edges, r), r))

    # Disconnected graph: 0->1, 2->3 (no relation between components)
    nodes = [0, 1, 2, 3]
    edges = [(0, 1), (2, 3)]
    r = fn(nodes, edges)
    results.append(("disconnected", is_valid_topo(nodes, edges, r), r))

    # Cycle: 0 -> 1 -> 2 -> 0
    nodes = [0, 1, 2]
    edges = [(0, 1), (1, 2), (2, 0)]
    r = fn(nodes, edges)
    results.append(("cycle", r is None or r == [], r))

    # Empty graph
    nodes = []
    edges = []
    r = fn(nodes, edges)
    results.append(("empty", r == [] or r is None, r))

    # Single node, no edges
    nodes = [0]
    edges = []
    r = fn(nodes, edges)
    results.append(("single_node", r == [0], r))

    # Diamond: 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3
    nodes = [0, 1, 2, 3]
    edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
    r = fn(nodes, edges)
    results.append(("diamond", is_valid_topo(nodes, edges, r), r))

    # Self-loop: 0 -> 0 (cycle)
    nodes = [0]
    edges = [(0, 0)]
    r = fn(nodes, edges)
    results.append(("self_loop", r is None or r == [], r))

    # Multiple edges same direction
    nodes = [0, 1, 2]
    edges = [(0, 1), (0, 1), (1, 2)]
    r = fn(nodes, edges)
    results.append(("dup_edges", is_valid_topo(nodes, edges, r), r))

    # Larger graph
    nodes = list(range(6))
    edges = [(5, 2), (5, 0), (4, 0), (4, 1), (2, 3), (3, 1)]
    r = fn(nodes, edges)
    results.append(("larger", is_valid_topo(nodes, edges, r), r))

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    return passed, total, results

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_b06.py <solution_path>")
        sys.exit(1)
    passed, total, results = test_topo_sort(sys.argv[1])
    print(f"B06 Topological Sorting: {passed}/{total} passed")
    for name, ok, val in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status} (returned {val})")
