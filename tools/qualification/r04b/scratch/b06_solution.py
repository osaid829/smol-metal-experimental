def topo_sort(nodes, edges):
    """Perform topological sorting on a directed graph.

    Args:
        nodes: list of node identifiers (integers or strings).
        edges: list of (u, v) tuples meaning u must come before v.

    Returns:
        A list of nodes in valid topological order, or None if the
        graph contains a cycle.
    """
    # Normalize inputs defensively.
    if nodes is None:
        return []
    if edges is None:
        edges = []

    node_set = set(nodes)

    adj = {n: [] for n in node_set}
    indegree = {n: 0 for n in node_set}

    seen_edges = set()
    for u, v in edges:
        if (u, v) in seen_edges:
            continue  # duplicate edge -> ignore
        seen_edges.add((u, v))

        # Treat unknown endpoints as implicit nodes.
        if u not in adj:
            adj[u] = []
            indegree[u] = 0
            node_set.add(u)
        if v not in adj:
            adj[v] = []
            indegree[v] = 0
            node_set.add(v)

        adj[u].append(v)
        indegree[v] += 1

    # Kahn's algorithm.
    zero_indegree = [n for n in adj if indegree[n] == 0]
    result = []

    while zero_indegree:
        u = zero_indegree.pop()
        result.append(u)
        for v in adj[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                zero_indegree.append(v)

    # Remaining nodes are part of (or downstream of) a cycle.
    if len(result) != len(adj):
        return None

    return result
