"""Finite-window policies on an ordered, variable-depth trie of genuine forks."""
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import accumulate
from math import exp

ONE = Q(1)


class Shape:
    """A score-free topology. Leaf ids are nonnegative. Fork ids are negative."""
    def __init__(self, paths):
        self.n = len(paths)
        self.children, self.prefix, self.height = {}, {}, {}
        self.mask = {i: 1 << i for i in range(self.n)}
        self.first = {i: i for i in range(self.n)}
        self.height.update({i: 0 for i in range(self.n)})

        def node(ids, k):
            if len(ids) == 1:
                return ids[0]
            groups = defaultdict(list)
            for i in ids:
                assert k < len(paths[i]), "paths must be distinct and prefix free"
                groups[paths[i][k]].append(i)
            if len(groups) == 1:
                return node(ids, k + 1)
            v = -1 - len(self.prefix)
            self.prefix[v] = tuple(paths[ids[0]][:k])
            self.children[v] = {x: node(g, k + 1) for x, g in sorted(groups.items())}
            self.height[v] = 1 + max(self.height[u] for u in self.children[v].values())
            self.mask[v] = sum(1 << i for i in ids)
            self.first[v] = min(ids)
            return v
        self.root = node(list(range(self.n)), 0)
        self.h = self.height[self.root]
        self.forks = len(self.children)
        assert self.h > 0
        self.visible = {}
        for d in range(1, self.h + 1):
            for v, kids in self.children.items():
                self.visible[v, d] = (1 << ~v) | sum(self.visible.get((u, d - 1), 0)
                                                     for u in kids.values())


def choose(tree, query, p, policy, ell):
    """The only accessor for distributions is query(fork_id).
    Truncate pays one unit per surviving boundary node. Rolling replans on arrival.
    Both policies use the shortest count-optimal prefix at every tied decision.
    """
    assert policy in ("path", "roll", "compact", "truncate")
    levels = ell + 1
    assert 1 <= levels <= tree.h
    if policy == "compact":
        assert levels == tree.h
    if policy == "path":
        assert levels == 1
    # query returns ranked (child id, cumulative mass) pairs.
    seen = {}
    windows = 0

    def reveal(v):
        if v not in seen:
            assert windows & (1 << ~v)
            seen[v] = query(v)
        return seen[v]

    @lru_cache(None)
    def solve(v, t, d):
        if v >= 0 or d == 0:
            return (1, None, None)
        edges = reveal(v)
        best = tree.n + 1, None, None
        for j, (_, q) in enumerate(edges, 1):
            if j >= best[0]:  # j children cost at least j, ties favor shorter prefix
                break
            if q < t:
                continue
            num = j
            if d > 1:
                for u, _ in edges[:j]:
                    if u < 0:
                        num += solve(u, t / q, d - 1)[0] - 1
                        if num >= best[0]:
                            break
            if num < best[0]:
                best = num, j, q
        assert best[1] is not None
        return best

    def walk(v, t, d):
        nonlocal windows
        if v >= 0:
            return tree.mask[v]
        if policy in ("roll", "path"):
            d = min(levels, tree.height[v])
        if not d:
            return tree.mask[v]  # all completions, without reading hidden probabilities
        windows |= tree.visible[v, d]
        _, j, q = solve(v, t, d)
        return sum(walk(u, t / q, d - 1) for u, _ in reveal(v)[:j])
    mask = walk(tree.root, p, levels)
    root_degree = solve(tree.root, p, levels)[1]
    reads = sum(1 << ~v for v in seen)
    solve.cache_clear()
    assert reads & ~windows == 0 and mask
    return mask, root_degree, reads, windows


def by_mass(tree, w):
    """Independent representation for replay, reconstructed only from leaf weights."""
    mass, groups = dict(enumerate(w)), {}
    for v, kids in tree.children.items():
        mass[v] = sum(mass[u] for u in kids.values())
        order = sorted(kids.values(), key=lambda u: (-mass[u], tree.first[u]))
        groups[v] = [(u, mass[u] / mass[v]) for u in order]
    return groups


def frontier(tree, groups):
    """Independent inverse DP. Retain best minimum product for each count."""
    def solve(v):
        if v >= 0:
            return {1: ONE}
        forest = {0: ONE}
        best = {}
        q = Q(0)
        for u, a in groups[v]:
            parts = solve(u)
            q += a
            joined = {}
            for i, x in forest.items():
                for j, y in parts.items():
                    joined[i+j] = max(joined.get(i+j, 0), min(x, y))
            forest = joined
            for n, z in joined.items():
                best[n] = max(best.get(n, 0), q*z)
        return best
    return sorted(solve(tree.root).items())


def audit(tree, w, groups, p, mask, root_degree):
    """Recover selected prefixes from a leaf mask and check every path and probability."""
    products = {}
    forks = 0

    def visit(v, z, pr):
        nonlocal forks
        if v >= 0:
            assert z >= p and z * pr == w[v]
            products[v] = z
            return
        forks |= 1 << ~v
        kept = []
        q = Q(0)
        for u, a in groups[v]:
            if tree.mask[u] & mask:
                kept.append((u, a))
                q += a
        assert kept and kept == groups[v][:len(kept)], "non-prefix selection"
        if v == tree.root:
            assert len(kept) == root_degree
        for u, a in kept:
            visit(u, z*q, pr*a/q)
    visit(tree.root, ONE, ONE)
    assert sum(1 << i for i in products) == mask
    assert sum(w[i]/z for i, z in products.items()) == 1
    return products, forks
