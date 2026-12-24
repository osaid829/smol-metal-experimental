class LRUCache:
    """Least Recently Used cache with O(1) get and put."""

    __slots__ = ("capacity", "_map", "_head", "_tail")

    class _Node:
        __slots__ = ("key", "value", "prev", "next")

        def __init__(self, key=None, value=None):
            self.key = key
            self.value = value
            self.prev = None
            self.next = None

    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self._map = {}                      # key -> Node
        # Sentinel nodes simplify insertion/removal edge cases.
        self._head = self._Node()          # most recently used side
        self._tail = self._Node()          # least recently used side
        self._head.next = self._tail
        self._tail.prev = self._head

    # ---- linked list helpers -------------------------------------------
    def _remove(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev
        node.prev = node.next = None

    def _add_front(self, node):
        node.prev = self._head
        node.next = self._head.next
        self._head.next.prev = node
        self._head.next = node

    def _move_to_front(self, node):
        self._remove(node)
        self._add_front(node)

    # ---- public API ---------------------------------------------------
    def get(self, key: int) -> int:
        node = self._map.get(key)
        if node is None:
            return -1
        self._move_to_front(node)
        return node.value

    def put(self, key: int, value: int) -> None:
        node = self._map.get(key)
        if node is not None:
            node.value = value
            self._move_to_front(node)
            return

        while len(self._map) >= self.capacity:
            lru = self._tail.prev           # least recently used real node
            self._remove(lru)
            del self._map[lru.key]

        new = self._Node(key, value)
        self._map[key] = new
        self._add_front(new)

    def __len__(self) -> int:
        return len(self._map)

    def __contains__(self, key: int) -> bool:
        return key in self._map
