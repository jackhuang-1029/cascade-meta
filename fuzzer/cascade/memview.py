# SPDX-License-Identifier: GPL-3.0-only
#
# Re-implementation of MemoryView using an AVL-balanced BST.
# Each node represents a free interval [start, end).
# All operations are O(log n) in the number of free intervals.

import random

DO_ASSERT = True
MEMVIEW_ALLOC_MAX_ATTEMPTS = 1000


# ---------- AVL Node ----------
class IntervalNode:
    __slots__ = ("start", "end", "left", "right", "height")

    def __init__(self, start, end):
        self.start = start
        self.end = end
        self.left = None
        self.right = None
        self.height = 1


# ---------- AVL Tree ----------
class IntervalAVL:
    """AVL tree of disjoint [start, end) intervals ordered by start."""

    def __init__(self, memsize: int):
        self.root = IntervalNode(0, memsize)

    # ---- utility ----
    def _height(self, n):
        return n.height if n else 0

    def _update_height(self, n):
        n.height = max(self._height(n.left), self._height(n.right)) + 1
        return n

    def _balance_factor(self, n):
        return self._height(n.left) - self._height(n.right)

    # ---- rotations ----
    def _rotate_right(self, y):
        x = y.left
        t2 = x.right
        x.right = y
        y.left = t2
        self._update_height(y)
        self._update_height(x)
        return x

    def _rotate_left(self, x):
        y = x.right
        t2 = y.left
        y.left = x
        x.right = t2
        self._update_height(x)
        self._update_height(y)
        return y

    def _rebalance(self, n):
        self._update_height(n)
        bf = self._balance_factor(n)
        if bf > 1:
            if self._balance_factor(n.left) < 0:
                n.left = self._rotate_left(n.left)
            return self._rotate_right(n)
        if bf < -1:
            if self._balance_factor(n.right) > 0:
                n.right = self._rotate_right(n.right)
            return self._rotate_left(n)
        return n

    # ---- insertion ----
    def _insert(self, root, node):
        if not root:
            return node
        if node.end <= root.start:
            root.left = self._insert(root.left, node)
        elif node.start >= root.end:
            root.right = self._insert(root.right, node)
        else:
            raise ValueError("Overlapping interval insertion")
        return self._rebalance(root)

    def insert_interval(self, start, end):
        self.root = self._insert(self.root, IntervalNode(start, end))

    # ---- deletion ----
    def _min_node(self, n):
        while n.left:
            n = n.left
        return n

    def _delete(self, root, start):
        if not root:
            return None
        if start < root.start:
            root.left = self._delete(root.left, start)
        elif start > root.start:
            root.right = self._delete(root.right, start)
        else:
            # found
            if not root.left:
                return root.right
            if not root.right:
                return root.left
            succ = self._min_node(root.right)
            root.start, root.end = succ.start, succ.end
            root.right = self._delete(root.right, succ.start)
        return self._rebalance(root) if root else None

    def delete_interval(self, start):
        self.root = self._delete(self.root, start)

    # ---- search ----
    def find_containing(self, addr):
        cur = self.root
        while cur:
            if addr < cur.start:
                cur = cur.left
            elif addr >= cur.end:
                cur = cur.right
            else:
                return cur
        return None

    def inorder(self):
        out = []
        stack = []
        cur = self.root
        while stack or cur:
            while cur:
                stack.append(cur)
                cur = cur.left
            cur = stack.pop()
            out.append((cur.start, cur.end))
            cur = cur.right
        return out


# ---------- MemoryView using AVL ----------
class MemoryView:
    def __init__(self, memsize: int):
        self.tree = IntervalAVL(memsize)
        self.memsize = memsize
        self.occupied_addrs = 0

    # ---- Query helpers ----
    def is_mem_free(self, addr: int):
        return self.tree.find_containing(addr) is not None

    def is_mem_range_free(self, start: int, end: int):
        node = self.tree.find_containing(start)
        return node is not None and end <= node.end

    def get_available_contig_space(self, addr: int):
        node = self.tree.find_containing(addr)
        return 0 if not node else (node.end - addr)

    # ---- Allocation ----
    def alloc_mem_range(self, start: int, end: int):
        if DO_ASSERT:
            assert end > start, f"Expected start ({start}) < end ({end}) in alloc_mem_range."
        node = self.tree.find_containing(start)
        if not node or end > node.end:
            raise ValueError(f"Memory range <{start},{end}> not free.")
        old_start, old_end = node.start, node.end
        self.tree.delete_interval(old_start)
        if old_start < start:
            self.tree.insert_interval(old_start, start)
        if end < old_end:
            self.tree.insert_interval(end, old_end)
        self.occupied_addrs += end - start

    def alloc_from_store_instruction(self, store_instr_str: str, addr: int):
        width_map = {"sb": 1, "sh": 2, "sw": 4, "fsw": 4, "sd": 8, "fsd": 8}
        opwidth = width_map.get(store_instr_str)
        if not opwidth:
            raise ValueError(f"Unexpected store instruction string: {store_instr_str}")
        l = max(addr, 0)
        r = min(addr + opwidth, self.memsize)
        if r > l:
            self.alloc_mem_range(l, r)

    # ---- Random allocation ----
    def gen_random_free_addr(self, alignment_bits, min_space, left_bound, right_bound,
                             max_attempts=MEMVIEW_ALLOC_MAX_ATTEMPTS):
        left_bound = max(left_bound, 0)
        right_bound = min(right_bound, self.memsize)
        if DO_ASSERT:
            assert left_bound < right_bound
        for _ in range(max_attempts):
            base = random.randrange(
                (left_bound + (1 << alignment_bits) - 1) >> alignment_bits,
                (right_bound - min_space) >> alignment_bits
            ) << alignment_bits
            if min_space == 0 or self.is_mem_range_free(base, base + min_space):
                return base
        return None

    # ---- Stats & Debug ----
    def get_allocated_ratio(self):
        free_sum = sum(e - s for s, e in self.tree.inorder())
        return (self.memsize - free_sum) / self.memsize

    def to_string(self):
        return str(self.tree.inorder())

