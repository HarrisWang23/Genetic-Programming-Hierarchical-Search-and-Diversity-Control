"""Budgeted search, with separate breeding population and discovery archive."""
import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .metrics import daily_ic, signature
from .tree import Tree, breed, grow, shallow


@dataclass(frozen=True)
class Candidate:
    tree: Tree
    ic: float
    sign: int


def search(x, y, start, cfg, mode):
    rng = random.Random(cfg.seed)
    hierarchical = mode != "plain"
    qd = mode in ("exact", "pca")
    threshold = .9 if mode == "pca" else .7
    archive, fingerprints, history = [], [], []
    seen = set()

    @lru_cache(maxsize=64)
    def values(tree):
        return tree.evaluate(x)[start:]

    def score(tree):
        seen.add(tree)
        a = values(tree)
        if not np.isfinite(a).all():
            return None
        ic = daily_ic(a, y)
        if not np.isfinite(ic).all():
            return None
        mean = float(ic.mean())
        return Candidate(tree, abs(mean), 1 if mean >= 0 else -1)

    def admit(c):
        if c.tree in known:
            return False
        if qd:
            z = signature(values(c.tree), mode)
            if not np.isfinite(z).all() or any(abs(z @ v) >= threshold for v in fingerprints):
                return False
            fingerprints.append(z)
        known.add(c.tree)
        archive.append(c)
        return True

    def best(items):
        return sorted(items, key=lambda c: -c.ic)

    known = set()
    genes = []
    for depth in range(1, cfg.depth + 1):
        before = len(seen)
        if depth == 1:
            trees = list(shallow())
        else:
            trees = [grow(rng, depth, genes if hierarchical else ())
                     for _ in range(cfg.population * cfg.warm)]
        pool = best([c for t in dict.fromkeys(trees) if (c := score(t))])
        pop = pool[:cfg.population]
        for c in pop:
            admit(c)
        accepted = 0
        if depth > 1 and len(pop) >= 2:
            for _ in range(cfg.rounds):
                i, j = rng.sample(range(len(pop)), 2)
                a, b = pop[i], pop[j]
                kids = list(breed(rng, a.tree, b.tree, cfg.mutation))
                pair = [score(t) for t in kids]
                if None in pair or kids[0] == kids[1]:
                    continue
                winner, other = best(pair)
                if winner.ic <= max(a.ic, b.ic) or not admit(winner):
                    continue
                # The companion can remain breeding material even when redundant.
                admit(other)
                pop[i], pop[j] = winner, other
                accepted += 1
        layer = best([c for c in archive if c.tree.depth == depth])
        genes = [c.tree for c in layer[:cfg.population]]
        history.append(dict(depth=depth, unique_evaluated=len(seen)-before,
                            replacements=accepted, archived=len(layer),
                            best_ic=layer[0].ic if layer else None))
    return best(archive), history
