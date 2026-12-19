"""Immutable syntax trees with pointwise and trailing operators."""
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from .data import FIELDS

OPS = dict(add=2, sub=2, mul=2, div=2, mean5=1, std5=1, delta5=1, rank=1)


@dataclass(frozen=True)
class Tree:
    op: str
    args: tuple = ()

    @property
    def depth(self):
        return 1 + max((a.depth for a in self.args), default=-1)

    def __str__(self):
        return self.op if not self.args else f"{self.op}({','.join(map(str, self.args))})"

    def evaluate(self, x):
        if not self.args:
            return x[self.op]
        arrays = [a.evaluate(x) for a in self.args]
        a = arrays[0]
        with np.errstate(all="ignore"):
            if self.op == "div":
                b = arrays[1]
                return np.divide(a, b, out=np.full_like(a, np.nan), where=abs(b) > 1e-12)
            if len(arrays) == 2:
                return {"add": np.add, "sub": np.subtract, "mul": np.multiply}[self.op](*arrays)
            df = pd.DataFrame(a)
            if self.op == "rank":
                return df.rank(axis=1, pct=True).to_numpy()
            if self.op == "delta5":
                return df.diff(5).to_numpy()
            window = df.rolling(5)
            return (window.mean() if self.op == "mean5" else window.std()).to_numpy()


LEAVES = tuple(map(Tree, FIELDS))


def shallow():
    for op, n in OPS.items():
        for args in product(LEAVES, repeat=n):
            yield Tree(op, args)


def grow(rng, depth, genes=()):
    if depth == 0:
        return rng.choice(LEAVES)
    op = rng.choice(list(OPS))
    first = rng.choice(genes) if genes else grow(rng, depth - 1)
    args = [first]
    if OPS[op] == 2:
        args.append(grow(rng, rng.randrange(depth)))
        rng.shuffle(args)
    return Tree(op, tuple(args))


def swap(tree, index, branch):
    children = list(tree.args)
    children[index] = branch
    return Tree(tree.op, tuple(children))


def breed(rng, a, b, mutation):
    """Exchange equally deep root genes, then optionally regrow a branch."""
    pairs = [(i, j) for i, u in enumerate(a.args) for j, v in enumerate(b.args)
             if u.depth == v.depth]
    i, j = rng.choice(pairs)
    for child in (swap(a, i, b.args[j]), swap(b, j, a.args[i])):
        if rng.random() < mutation:
            k = rng.randrange(len(child.args))
            child = swap(child, k, grow(rng, child.args[k].depth))
        yield child
