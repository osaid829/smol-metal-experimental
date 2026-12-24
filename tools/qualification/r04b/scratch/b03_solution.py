def find_first_ge(arr, target):
    """Return the first index i with arr[i] >= target, or -1 if none exists."""
    n = len(arr)
    if n == 0:
        return -1

    lo, hi = 0, n          # search in [lo, hi); invariant: answer lies in [lo, hi]
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] >= target:
            hi = mid        # mid is a candidate; keep it in the range
        else:
            lo = mid + 1    # mid too small; discard it

    return lo if lo < n else -1
