"""Block trie. One instance per engine, never shared with the routing predictor."""

from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass(eq=False)
class Node:
    block: tuple
    parent: object = None
    children: dict[tuple, "Node"] = field(default_factory=dict)
    refs: int = 0


class PrefixIndex:
    """Only full blocks count. LRU eviction removes unpinned leaves first."""

    def __init__(self, blocks, block_size):
        if min(blocks, block_size) < 1:
            raise ValueError("capacity and block_size must be positive")
        self.capacity = blocks
        self.size = block_size
        self.root = Node(())
        self.lru = OrderedDict()

    def _blocks(self, tokens):
        for start in range(0, len(tokens) - self.size + 1, self.size):
            yield tuple(tokens[start : start + self.size])

    def match(self, tokens):
        node = self.root
        hits = 0
        for block in self._blocks(tokens):
            node = node.children.get(block)
            if node is None:
                break
            hits += self.size
        return hits

    def acquire(self, tokens):
        """Record a path, returning a reservation to release at request completion."""
        node = self.root
        pinned = []
        for block in self._blocks(tokens):
            if block not in node.children:
                if len(self.lru) >= self.capacity:
                    victim = next(
                        (n for n in self.lru if not n.refs and not n.children), None
                    )
                    if victim is None:
                        break  # no cacheable space, serve the suffix uncached
                    del victim.parent.children[victim.block]
                    del self.lru[victim]
                node.children[block] = Node(block, node)
            node = node.children[block]
            node.refs += 1
            self.lru[node] = None
            self.lru.move_to_end(node)
            pinned.append(node)
        return pinned

    @staticmethod
    def release(reservation):
        for node in reservation:
            if node.refs <= 0:
                raise ValueError("unbalanced release")
            node.refs -= 1
        reservation.clear()
