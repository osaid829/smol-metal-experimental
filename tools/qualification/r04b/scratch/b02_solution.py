def is_balanced(s):
    """Return True if all bracket pairs () [] {} <> are properly nested and matched."""
    opens = {'(': ')', '[': ']', '{': '}', '<': '>'}
    closes = set(opens.values())

    stack = []
    for ch in s:
        if ch in opens:
            stack.append(ch)
        elif ch in closes:
            if not stack or opens[stack.pop()] != ch:
                return False
    return not stack
