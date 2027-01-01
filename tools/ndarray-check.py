#!/usr/bin/env python3
"""Compare random nl-ndarray expressions with NumPy.

  ndarray-check.py [--count N] [--seed S] [--impl emacs|nelisp] [--tamper] [--only NAME]

Every case is a Lisp expression and the same computation in NumPy.  All Lisp
expressions run in one process.  --tamper changes some results before they are
printed; the check must then fail.
"""
import argparse
import atexit
import decimal
import io
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTOL = 1e-10

# ---------------------------------------------------------------- Lisp text

def scalar(x):
    if isinstance(x, (bool, np.bool_)):
        return "t" if x else ":false"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if math.isnan(x):
        return "0.0e+NaN"
    if math.isinf(x):
        return "1.0e+INF" if x > 0 else "-1.0e+INF"
    return repr(x)


def tname(a):
    return {"f": "float", "i": "int", "u": "int", "b": "bool"}[a.dtype.kind]


def lisp(a):
    """The Lisp expression that makes the NumPy array A."""
    a = np.asarray(a)
    return "(nl-ndarray-make '(%s) '(%s) '%s)" % (
        " ".join(map(str, a.shape)), " ".join(scalar(x) for x in a.ravel()), tname(a))


def ints(seq):
    return "'(%s)" % " ".join(str(int(x)) for x in seq)


def sym(value):
    return "nil" if value is None else str(value)

# ---------------------------------------------------------------- random data


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)

    def dim(self):
        return self.r.choice([0, 1, 1, 2, 2, 3, 3, 4])

    def shape(self, lo=0, hi=3):
        return tuple(self.dim() for _ in range(self.r.randint(lo, hi)))

    def kind(self):
        return self.r.choice(["float", "float", "int", "int", "bool"])

    def value(self, kind, special=False):
        r = self.r
        if kind == "bool":
            return r.random() < 0.5
        if special and r.random() < 0.08:
            return r.choice([np.nan, np.inf, -np.inf, 0.0, -0.0]) if kind == "float" else 0
        if kind == "int":
            return r.randint(-6, 6)
        return r.choice([r.randint(-8, 8) / 2.0, r.uniform(-10, 10)])

    def array(self, shape=None, kind=None, special=False, lo=0, hi=3):
        shape = self.shape(lo, hi) if shape is None else shape
        kind = kind or self.kind()
        n = int(np.prod(shape, dtype=int))
        dtype = {"float": np.float64, "int": np.int64, "bool": bool}[kind]
        return np.array([self.value(kind, special) for _ in range(n)], dtype=dtype).reshape(shape)

    def axis(self, rank):
        return self.r.randrange(-rank, rank)

    def broadcast_pair(self, **kw):
        base = self.shape(0, 3)
        def one():
            s = list(base[self.r.randint(0, len(base)):])
            return tuple(1 if self.r.random() < 0.3 else d for d in s)
        a, b = one(), tuple(base)
        if self.r.random() < 0.5:
            a, b = b, a
        if self.r.random() < 0.05:
            a = a + (5,)
        return self.array(a, **kw), self.array(b, **kw)


# Each generator returns (lisp-expression, thunk-giving-the-NumPy-result).
CASES = {}


def case(f):
    CASES[f.__name__] = f
    return f


@case
def reshape(g):
    a = g.array()
    n = a.size
    opts = [[-1], [n], [1, -1], [-1, 1]]
    if n:
        d = g.r.choice([i for i in range(1, n + 1) if n % i == 0])
        opts += [[d, -1], [-1, d], [d, n // d, 1]]
    else:
        opts += [[0, 3], [2, -1], [0, -1]]
    s = g.r.choice(opts)
    return "(nl-ndarray-reshape %s %s)" % (lisp(a), ints(s)), lambda: a.reshape(s)


@case
def transpose(g):
    a = g.array()
    axes = list(range(a.ndim))
    g.r.shuffle(axes)
    axes = [x - a.ndim if g.r.random() < 0.3 else x for x in axes]
    if not axes or g.r.random() < 0.3:
        return "(nl-ndarray-transpose %s)" % lisp(a), lambda: a.T
    return "(nl-ndarray-transpose %s %s)" % (lisp(a), ints(axes)), lambda: a.transpose(axes)


@case
def swapaxes(g):
    a = g.array(lo=1)
    i, j = g.axis(a.ndim), g.axis(a.ndim)
    return "(nl-ndarray-swapaxes %s %d %d)" % (lisp(a), i, j), lambda: a.swapaxes(i, j)


@case
def expand_squeeze(g):
    a = g.array()
    if g.r.random() < 0.5:
        i = g.r.randrange(-a.ndim - 1, a.ndim + 1)
        return "(nl-ndarray-expand-dims %s %d)" % (lisp(a), i), lambda: np.expand_dims(a, i)
    return "(nl-ndarray-squeeze %s)" % lisp(a), lambda: a.squeeze()


@case
def broadcast_to(g):
    a, b = g.broadcast_pair()
    return ("(nl-ndarray-broadcast-to %s %s)" % (lisp(a), ints(b.shape)),
            lambda: np.broadcast_to(a, b.shape))


@case
def join(g):
    base = list(g.shape(1, 3))
    axis = g.axis(len(base))
    kinds = g.r.choice([["int"], ["float"], ["bool"], ["int", "float"], ["int", "bool"]])
    arrays = []
    stack = g.r.random() < 0.4
    for _ in range(g.r.randint(1, 3)):
        s = list(base)
        if not stack:
            s[axis] = g.dim()
        arrays.append(g.array(tuple(s), g.r.choice(kinds)))
    exprs = "(list %s)" % " ".join(map(lisp, arrays))
    if stack:
        return "(nl-ndarray-stack %s :axis %d)" % (exprs, axis), lambda: np.stack(arrays, axis)
    if g.r.random() < 0.15:
        return ("(nl-ndarray-concatenate %s :axis nil)" % exprs,
                lambda: np.concatenate(arrays, None))
    return ("(nl-ndarray-concatenate %s :axis %d)" % (exprs, axis),
            lambda: np.concatenate(arrays, axis))


@case
def split(g):
    a = g.array(lo=1)
    axis = g.axis(a.ndim)
    if g.r.random() < 0.5:
        s = g.r.randint(1, 3)
        return "(nl-ndarray-split %s %d :axis %d)" % (lisp(a), s, axis), lambda: np.split(a, s, axis)
    s = sorted(g.r.randint(-3, 5) for _ in range(g.r.randint(1, 3)))
    return ("(nl-ndarray-split %s %s :axis %d)" % (lisp(a), ints(s), axis),
            lambda: np.split(a, s, axis))


@case
def repeat_tile(g):
    a = g.array()
    if g.r.random() < 0.5:
        reps = [g.r.randint(0, 3) for _ in range(g.r.randint(1, 3))]
        return "(nl-ndarray-tile %s %s)" % (lisp(a), ints(reps)), lambda: np.tile(a, reps)
    if a.ndim and g.r.random() < 0.7:
        axis = g.axis(a.ndim)
        n = a.shape[axis]
        if g.r.random() < 0.5:
            c = [g.r.randint(0, 3) for _ in range(n)]
            if n:
                return ("(nl-ndarray-repeat %s %s :axis %d)" % (lisp(a), ints(c), axis),
                        lambda: np.repeat(a, c, axis))
        c = g.r.randint(0, 3)
        return "(nl-ndarray-repeat %s %d :axis %d)" % (lisp(a), c, axis), lambda: np.repeat(a, c, axis)
    c = g.r.randint(0, 3)
    return "(nl-ndarray-repeat %s %d)" % (lisp(a), c), lambda: np.repeat(a, c)


@case
def flip_roll(g):
    a = g.array(lo=1)
    axis = g.axis(a.ndim)
    k = g.r.randint(-7, 7)
    return g.r.choice([
        ("(nl-ndarray-flip %s)" % lisp(a), lambda: np.flip(a)),
        ("(nl-ndarray-flip %s %d)" % (lisp(a), axis), lambda: np.flip(a, axis)),
        ("(nl-ndarray-roll %s %d)" % (lisp(a), k), lambda: np.roll(a, k)),
        ("(nl-ndarray-roll %s %d :axis %d)" % (lisp(a), k, axis), lambda: np.roll(a, k, axis)),
    ])


@case
def pad(g):
    a = g.array(lo=1)
    w = [(g.r.randint(0, 2), g.r.randint(0, 2)) for _ in range(a.ndim)]
    text = "'(%s)" % " ".join("(%d %d)" % p for p in w)
    if a.size and g.r.random() < 0.4:
        return "(nl-ndarray-pad %s %s :mode 'edge)" % (lisp(a), text), lambda: np.pad(a, w, "edge")
    v = g.value(tname(a))
    return ("(nl-ndarray-pad %s %s :value %s)" % (lisp(a), text, scalar(v)),
            lambda: np.pad(a, w, constant_values=v))


def one_spec(g, n):
    """An index of an axis of length N: (lisp, selector-for-np.ix_, drops)."""
    kind = g.r.choice(["int", "range", "range", "list", "mask", "all"])
    if kind == "int":
        i = g.r.randint(-n - 1, n)
        return str(i), i, True
    if kind == "range":
        p = [g.r.choice([None, g.r.randint(-6, 6)]) for _ in range(2)]
        p.append(g.r.choice([None, 1, 2, -1, -2, 3]))
        return ("(nl-ndarray-range %s)" % " ".join(map(sym, p)),
                np.arange(n)[slice(*p)], False)
    if kind == "list" and n:
        v = [g.r.randint(-n, n - 1) for _ in range(g.r.randint(1, 4))]
        return ints(v), np.array(v), False
    if kind == "mask" and n:
        m = [g.r.random() < 0.5 for _ in range(n)]
        return ("'(%s)" % " ".join(map(scalar, m)), np.flatnonzero(m), False)
    return ":all", np.arange(n), False


def select(shape, specs):
    """Index arrays for np.ix_ and the result shape."""
    index, out = [], []
    for axis, n in enumerate(shape):
        if axis < len(specs):
            _, sel, drops = specs[axis]
        else:
            sel, drops = np.arange(n), False
        if drops:
            if not -n <= sel < n:
                raise IndexError(sel)
            index.append(np.array([sel]))
        else:
            index.append(np.asarray(sel, dtype=int))
            out.append(len(sel))
    return (np.ix_(*index) if index else ()), tuple(out)


@case
def index(g):
    a = g.array(lo=1)
    if g.r.random() < 0.15:
        m = g.array(a.shape[:g.r.randint(1, a.ndim)], "bool")
        return "(nl-ndarray-index %s %s)" % (lisp(a), lisp(m)), lambda: a[m]
    specs = [one_spec(g, n) for n in a.shape[:g.r.randint(0, a.ndim)]]

    def run():
        ix, out = select(a.shape, specs)
        return a[ix].reshape(out)
    return "(nl-ndarray-index %s %s)" % (lisp(a), " ".join(s[0] for s in specs)), run


@case
def assign(g):
    a = g.array(lo=1)
    specs = [one_spec(g, n) for n in a.shape[:g.r.randint(0, a.ndim)]]
    try:
        _, out = select(a.shape, specs)
    except IndexError:
        out = ()
    v = g.array(tuple(1 if g.r.random() < 0.3 else d for d in out[g.r.randint(0, len(out)):]))

    def run():
        ix, shape = select(a.shape, specs)
        b = a.copy()
        val = np.broadcast_to(v, shape).astype(a.dtype)
        full = tuple(len(i.ravel()) for i in ix)
        b[ix] = val.reshape(full)
        return b
    return ("(nl-ndarray-set! %s %s %s)" % (lisp(a), lisp(v), " ".join(s[0] for s in specs)), run)


@case
def take_nonzero_where(g):
    k = g.r.random()
    if k < 0.4:
        a = g.array(lo=1)
        axis = g.axis(a.ndim)
        n = a.shape[axis]
        idx = g.array(g.shape(0, 2) if n else (0,), "int")
        if n:
            idx = idx % n
        return ("(nl-ndarray-take %s %s :axis %d)" % (lisp(a), lisp(idx), axis),
                lambda: a.take(idx, axis))
    if k < 0.65:
        a = g.array(lo=1)
        return "(nl-ndarray-nonzero %s)" % lisp(a), lambda: list(np.nonzero(a))
    x, y = g.broadcast_pair()
    c = g.array(g.r.choice([x.shape, y.shape, ()]))
    return ("(nl-ndarray-where %s %s %s)" % (lisp(c), lisp(x), lisp(y)),
            lambda: np.where(c, x, y))


@case
def making(g):
    r = g.r
    k = r.randrange(4)
    if k == 0:
        a, b = r.randint(-8, 8), r.randint(-8, 8)
        s = r.choice([1, 2, 3, -1, -3])
        return "(nl-ndarray-arange %d %d %d)" % (a, b, s), lambda: np.arange(a, b, s)
    if k == 1:
        a, b = r.randint(-40, 40) / 10.0, r.randint(-40, 40) / 10.0
        s = r.choice([0.1, 0.3, 0.7, -0.2, 1.5])
        return ("(nl-ndarray-arange %s %s %s)" % (a, b, s), lambda: np.arange(a, b, s))
    if k == 2:
        a, b, n = r.uniform(-5, 5), r.uniform(-5, 5), r.randint(0, 9)
        e = r.random() < 0.6
        return ("(nl-ndarray-linspace %r %r %d :endpoint %s)" % (a, b, n, "t" if e else "nil"),
                lambda: np.linspace(a, b, n, endpoint=e))
    n, m, d = r.randint(0, 4), r.randint(0, 4), r.randint(-4, 4)
    return "(nl-ndarray-eye %d %d %d)" % (n, m, d), lambda: np.eye(n, m, d)

# ---------------------------------------------------------------- elementwise


def num(a):
    return a.astype(np.int64) if a.dtype == bool else a


def flt(a):
    return np.asarray(a, dtype=np.float64)


def call(name, *arrays):
    return "(nl-ndarray-%s %s)" % (name, " ".join(map(lisp, arrays)))


BINARY = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply,
    "div": lambda a, b: np.true_divide(num(a), num(b)),
    "floor-div": lambda a, b: np.floor_divide(num(a), num(b)),
    "mod": lambda a, b: np.mod(num(a), num(b)),
    "power": lambda a, b: np.power(num(a), num(b)),
    "maximum": np.maximum, "minimum": np.minimum,
    "arctan2": lambda a, b: np.arctan2(flt(a), flt(b)),
    "hypot": lambda a, b: np.hypot(flt(a), flt(b)),
    "equal-to": np.equal, "not-equal": np.not_equal, "less": np.less,
    "less-equal": np.less_equal, "greater": np.greater, "greater-equal": np.greater_equal,
    "logical-and": np.logical_and, "logical-or": np.logical_or, "logical-xor": np.logical_xor,
}


@case
def binary(g):
    name = g.r.choice(list(BINARY))
    a, b = g.broadcast_pair(special=True)
    return call(name, a, b), lambda: BINARY[name](a, b)


@case
def special_values(g):
    # All pairs of the awkward floats, or of small ints for the signs of % and //.
    name = g.r.choice(["add", "mul", "div", "floor-div", "mod", "power", "maximum",
                       "minimum", "hypot", "arctan2", "less"])
    if g.r.random() < 0.6:
        v = [np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, -1.0, 2.5, -7.5, 3.0]
    else:
        v = [-7, -3, -1, 0, 1, 3, 7]
        if name == "power":
            v = [0, 1, 2, 3, -1]
    a = np.array(v)[:, None]
    b = np.array(v)[None, :]
    return call(name, a, b), lambda: BINARY[name](a, b)


UNARY = {
    "sqrt": np.sqrt, "exp": np.exp, "expm1": np.expm1, "log": np.log, "log2": np.log2,
    "log10": np.log10, "log1p": np.log1p, "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan, "sinh": np.sinh,
    "cosh": np.cosh, "tanh": np.tanh,
}
WHOLE = {
    "negative": np.negative, "abs": np.abs, "sign": np.sign, "square": np.square,
    "floor": np.floor, "ceil": np.ceil, "trunc": np.trunc,
}


@case
def unary(g):
    a = g.array(special=True)
    k = g.r.random()
    if k < 0.45:
        name = g.r.choice(list(UNARY))
        scale = g.r.choice([1.0, 0.1, 1e-9, 10.0, 100.0])
        a = flt(a) * scale
        return call(name, a), lambda: UNARY[name](a)
    if k < 0.55:
        name = g.r.choice(["isnan", "isinf", "isfinite", "logical-not"])
        f = {"logical-not": np.logical_not}.get(name) or getattr(np, name)
        return call(name, a), lambda: f(a)
    a = num(a)
    name = g.r.choice(list(WHOLE))
    return call(name, a), lambda: WHOLE[name](a)


def half_up(a, d):
    q = decimal.Decimal(1).scaleb(-d)

    def one(x):
        if isinstance(x, float) and not math.isfinite(x):
            return x
        with decimal.localcontext() as c:
            c.prec = 400
            y = decimal.Decimal(repr(x)).quantize(q, rounding=decimal.ROUND_HALF_UP)
        return type(x)(y)
    return np.array([one(x) for x in a.ravel().tolist()], dtype=a.dtype).reshape(a.shape)


@case
def rounding(g):
    kind = g.r.choice(["float", "float", "int"])
    n = g.r.randint(0, 8)
    d = g.r.randint(-2, 4)
    if kind == "int":
        a = np.array([g.r.choice([5, 15, 25, -25, -35, 50, 150, 149, -151, 7]) for _ in range(n)], np.int64)
    else:
        a = np.array([g.r.choice([g.r.randint(-4000, 4000) / 1000.0, g.r.randint(-99, 99) + 0.5,
                                  2.675, 1.005, 0.49999999999999994, -0.5, 1e22, np.nan, np.inf,
                                  g.r.uniform(-1e6, 1e6), 1234567.125]) for _ in range(n)], np.float64)
    if g.r.random() < 0.5:
        return "(nl-ndarray-round %s %d)" % (lisp(a), d), lambda: np.round(a, d)
    return "(nl-ndarray-round-half-up %s %d)" % (lisp(a), d), lambda: half_up(a, d)


@case
def clip_close(g):
    a = g.array(special=True)
    if g.r.random() < 0.5:
        a = num(a)
        lo = g.r.choice([None, g.r.randint(-4, 4)])
        hi = g.r.choice([None, g.r.randint(-4, 4)]) if lo is not None else g.r.randint(-4, 4)
        return ("(nl-ndarray-clip %s %s %s)" % (lisp(a), sym(lo), sym(hi)),
                lambda: np.clip(a, lo, hi))
    b = flt(num(a)) * g.r.choice([1.0, 1.000001, 1.001])
    return call("isclose", a, b), lambda: np.isclose(a, b)

# ---------------------------------------------------------------- reductions


def axis_arg(g, a):
    """(lisp keywords, numpy keywords) for a random axis and keepdims."""
    keep = g.r.random() < 0.25
    k = g.r.random()
    if a.ndim == 0 or k < 0.3:
        axis = None
    elif k < 0.85 or a.ndim < 2:
        axis = g.axis(a.ndim)
    else:
        axis = tuple(g.r.sample(range(a.ndim), 2))
    text = ""
    if axis is not None:
        text += " :axis %s" % (ints(axis) if isinstance(axis, tuple) else axis)
    if keep:
        text += " :keepdims t"
    return text, {"axis": axis, "keepdims": keep}


def rarray(g, lo=0, nan=0.2):
    a = g.array(lo=lo, hi=3)
    if a.dtype == np.float64 and a.size and g.r.random() < nan:
        for _ in range(g.r.randint(1, max(1, a.size // 2))):
            a.flat[g.r.randrange(a.size)] = g.r.choice([np.nan, np.nan, np.inf, -np.inf])
    return a


def single_axis(g, text, kw):
    if isinstance(kw["axis"], tuple):
        kw["axis"] = kw["axis"][0]
        text = " :axis %d%s" % (kw["axis"], " :keepdims t" if kw["keepdims"] else "")
    return text, kw


@case
def reductions(g):
    name = g.r.choice(["sum", "prod", "mean", "var", "std", "min", "max", "any", "all",
                       "argmin", "argmax", "median"])
    a = rarray(g)
    text, kw = axis_arg(g, a)
    extra = {}
    if name in ("argmin", "argmax"):
        text, kw = single_axis(g, text, kw)
    if name in ("var", "std"):
        d = g.r.choice([0, 0, 1, 2])
        extra["ddof"] = d
        text += " :ddof %d" % d
    f = getattr(np, name)
    b = num(a) if name == "median" else a
    return ("(nl-ndarray-%s %s%s)" % (name, lisp(a), text), lambda: f(b, **kw, **extra))


@case
def nan_reductions(g):
    name = g.r.choice(["nansum", "nanprod", "nanmean", "nanvar", "nanstd", "nanmin", "nanmax",
                       "nanargmin", "nanargmax", "nanmedian"])
    a = rarray(g, nan=0.8)
    if a.dtype == bool:
        a = num(a)
    text, kw = axis_arg(g, a)
    if name.startswith("nanarg"):
        text, kw = single_axis(g, text, kw)
    f = getattr(np, name)
    return "(nl-ndarray-%s %s%s)" % (name, lisp(a), text), lambda: f(a, **kw)


@case
def percentile(g):
    name = g.r.choice(["percentile", "nanpercentile"])
    a = num(rarray(g))
    q = g.r.choice([0, 25, 50, 75, 100, 90, 33.3, 101])
    text, kw = axis_arg(g, a)
    if name == "percentile" and g.r.random() < 0.2:
        qs = [g.r.randint(0, 100) for _ in range(g.r.randint(1, 3))]
        return ("(nl-ndarray-percentile %s %s%s)" % (lisp(a), ints(qs), text),
                lambda: np.percentile(a, qs, **kw))
    f = getattr(np, name)
    return "(nl-ndarray-%s %s %s%s)" % (name, lisp(a), q, text), lambda: f(a, q, **kw)


@case
def running(g):
    a = rarray(g)
    name = g.r.choice(["cumsum", "cumprod", "diff"])
    if name == "diff":
        a = g.array(lo=1)
        n, axis = g.r.randint(0, 3), g.axis(a.ndim)
        return "(nl-ndarray-diff %s :n %d :axis %d)" % (lisp(a), n, axis), lambda: np.diff(a, n, axis)
    f = getattr(np, name)
    if a.ndim and g.r.random() < 0.6:
        axis = g.axis(a.ndim)
        return "(nl-ndarray-%s %s :axis %d)" % (name, lisp(a), axis), lambda: f(a, axis=axis)
    return "(nl-ndarray-%s %s)" % (name, lisp(a)), lambda: f(a)

# ---------------------------------------------------------------- sorting, statistics


@case
def sorting(g):
    a = rarray(g, lo=1, nan=0.4)
    k = g.r.randrange(3)
    if k == 2:
        counts = g.r.random() < 0.5
        return ("(nl-ndarray-unique %s%s)" % (lisp(a), " :return-counts t" if counts else ""),
                lambda: list(np.unique(a, return_counts=True)) if counts else np.unique(a))
    name = ["sort", "argsort"][k]
    axis = g.r.choice([None, g.axis(a.ndim)])
    kw = {"kind": "stable"}
    return ("(nl-ndarray-%s %s :axis %s)" % (name, lisp(a), sym(axis)),
            lambda: getattr(np, name)(a, axis=axis, **kw))


@case
def search_count(g):
    k = g.r.randrange(3)
    if k == 0:
        s = np.sort(num(rarray(g, nan=0.3)).ravel())
        v = g.array(kind=g.r.choice(["int", "float"]), special=True)
        side = g.r.choice(["left", "right"])
        return ("(nl-ndarray-searchsorted %s %s :side '%s)" % (lisp(s), lisp(v), side),
                lambda: np.searchsorted(s, v, side))
    if k == 1:
        n = g.r.randint(0, 9)
        a = np.array([g.r.randint(-1 if g.r.random() < 0.05 else 0, 6) for _ in range(n)], np.int64)
        m = g.r.randint(0, 9)
        if g.r.random() < 0.5:
            w = g.array((n,), "float")
            return ("(nl-ndarray-bincount %s :weights %s :minlength %d)" % (lisp(a), lisp(w), m),
                    lambda: np.bincount(a, w, m) if n else np.zeros(m, float))
        return "(nl-ndarray-bincount %s :minlength %d)" % (lisp(a), m), lambda: np.bincount(a, minlength=m)
    a = g.array(kind=g.r.choice(["int", "float"]))
    text, kw = "", {}
    k = g.r.random()
    if k < 0.35:
        kw["bins"] = g.r.randint(1, 7)
        text += " :bins %d" % kw["bins"]
    elif k < 0.55:
        kw["bins"] = sorted(g.r.uniform(-10, 10) for _ in range(g.r.randint(2, 6)))
        text += " :bins '(%s)" % " ".join(map(scalar, kw["bins"]))
    if g.r.random() < 0.3 and not isinstance(kw.get("bins"), list):
        lo = g.r.randint(-8, 4)
        kw["range"] = (lo, lo + g.r.randint(0, 9))
        text += " :range '(%d %d)" % kw["range"]
    if a.size and g.r.random() < 0.3:
        kw["density"] = True
        text += " :density t"
    return "(nl-ndarray-histogram %s%s)" % (lisp(a), text), lambda: list(np.histogram(a, **kw))


def vector(g, lo=0, hi=7, kind=None):
    return g.array((g.r.randint(lo, hi),), kind or g.r.choice(["int", "float"]))


@case
def interpolation(g):
    k = g.r.randrange(4)
    if k == 0:
        n = g.r.randint(1, 6)
        xp = np.array(sorted(g.r.sample(range(-9, 10), n)), float) / 2
        fp = g.array((n,), "float")
        x = g.array(kind="float")
        if x.size and g.r.random() < 0.5:
            # With one point NumPy gives its value for nan; the package gives nan.
            x.flat[0] = g.r.choice(list(xp) + [np.nan if n > 1 else xp[0], 100.0, -100.0])
        text, kw = "", {}
        for side in ("left", "right"):
            if g.r.random() < 0.3:
                kw[side] = g.r.randint(-3, 3) * 1.5
                text += " :%s %s" % (side, kw[side])
        return ("(nl-ndarray-interp %s %s %s%s)" % (lisp(x), lisp(xp), lisp(fp), text),
                lambda: np.interp(x, xp, fp, **kw))
    if k == 1:
        y = g.array(lo=1)
        axis = g.axis(y.ndim)
        if g.r.random() < 0.5:
            x = g.array((y.shape[axis],), "float")
            return ("(nl-ndarray-trapezoid %s :x %s :axis %d)" % (lisp(y), lisp(x), axis),
                    lambda: np.trapezoid(flt(y), x, axis=axis))
        dx = g.r.choice([1.0, 0.5, 2.5])
        return ("(nl-ndarray-trapezoid %s :dx %s :axis %d)" % (lisp(y), dx, axis),
                lambda: np.trapezoid(flt(y), dx=dx, axis=axis))
    if k == 2:
        a, b = vector(g, 0 if g.r.random() < 0.1 else 1), vector(g, 1)
        mode = g.r.choice(["full", "same", "valid"])
        return ("(nl-ndarray-convolve %s %s :mode '%s)" % (lisp(a), lisp(b), mode),
                lambda: np.convolve(a, b, mode))
    c, x = vector(g), g.array(kind=g.r.choice(["int", "float"]))
    return ("(nl-ndarray-polyval %s %s)" % (lisp(c), lisp(x)),
            lambda: np.polyval(c, x) if c.size else np.zeros(x.shape, np.result_type(c, x)))


@case
def covariance(g):
    name = g.r.choice(["cov", "corrcoef"])
    cols = g.r.randint(2, 6)
    rowvar = g.r.random() < 0.7
    rows = g.r.randint(1, 3)
    shape = (rows, cols) if rowvar else (cols, rows)
    if g.r.random() < 0.2:
        shape = (cols,)
    a = g.array(shape, "float")
    text, kw = "", {}
    if not rowvar:
        text, kw = " :rowvar nil", {"rowvar": False}
    if g.r.random() < 0.25:
        y = g.array((cols,), "float")
        text += " :y %s" % lisp(y)
        kw["y"] = y
        if not rowvar:
            y = y[:, None] if a.ndim == 2 else y
            text = " :rowvar nil :y %s" % lisp(y)
            kw["y"] = y
    if name == "cov" and g.r.random() < 0.3:
        kw["ddof"] = 0
        text += " :ddof 0"
    f = getattr(np, name)
    # Sums that cancel to zero are compared less strictly.
    return "(nl-ndarray-%s %s%s)" % (name, lisp(a), text), lambda: f(a, **kw), 1e-8

# ---------------------------------------------------------------- linear algebra


def fmat(g, m=None, n=None, lead=()):
    m = g.r.randint(1, 5) if m is None else m
    n = g.r.randint(1, 5) if n is None else n
    size = int(np.prod(lead + (m, n), dtype=int))
    return np.array([g.r.uniform(-5, 5) for _ in range(size)], np.float64).reshape(lead + (m, n))


def exact(g, m, n, kind="int"):
    return g.array((m, n), kind)


@case
def products(g):
    d = lambda: g.r.choice([0, 1, 2, 3])
    kind = lambda: g.r.choice(["float", "int", "int", "bool"])
    k = d()
    what = g.r.choice(["matmul", "matmul", "dot", "inner", "outer"])
    lead = g.shape(0, 2)
    lead2 = tuple(1 if g.r.random() < 0.3 else x for x in lead[g.r.randint(0, len(lead)):])
    sa = g.r.choice([(k,), (d(), k), lead + (d(), k)])
    sb = g.r.choice([(k,), (k, d()), lead2 + (k, d())])
    if g.r.random() < 0.05:
        sb = (k + 1, 2)
    if what == "outer":
        sa, sb = g.shape(0, 2), g.shape(0, 2)
    if what == "inner":
        sa, sb = g.shape(0, 2) + (k,), g.shape(0, 2) + (k,)
    if g.r.random() < 0.08:
        sa = ()
    a, b = g.array(sa, kind()), g.array(sb, kind())
    return call(what, a, b), lambda: getattr(np, what)(a, b)


@case
def einsum(g):
    spec = g.r.choice(["ij,jk->ik", "i,i->", "i,j->ij", "ii->i", "ii", "ij->ji", "ij->i", "ij->j",
                       "ij,j->i", "ijk,kl->ijl", "ij,ij->", "ij,ij->ij", "i,ij,j->", "ij,jk,kl->il",
                       "ij", "ab,cb", "iij->j"])
    sizes = {c: g.r.choice([0, 1, 2, 3]) for c in "abcijkl"}
    inputs = spec.split("->")[0].split(",")
    kind = g.r.choice(["int", "float"])
    ops = [g.array(tuple(sizes[c] for c in s), kind) for s in inputs]
    return ('(nl-ndarray-einsum "%s" %s)' % (spec, " ".join(map(lisp, ops))),
            lambda: np.einsum(spec, *ops))


@case
def norms(g):
    a = g.array((g.r.randint(1, 4),), "float") if g.r.random() < 0.5 else fmat(g)
    if g.r.random() < 0.2:
        a = a * g.r.choice([1e200, 1e-200])
        return "(nl-ndarray-norm %s :axis 0)" % lisp(a), lambda: np.array(
            [math.hypot(*c) for c in np.atleast_2d(a.T)]).reshape(a.shape[1:])
    if a.ndim == 1:
        o = g.r.choice([None, 1, 2, 0, "inf", "-inf", 3])
    elif g.r.random() < 0.3:
        axis, o = g.r.choice([0, 1, -1]), g.r.choice([None, 1, 2, "inf"])
        return ("(nl-ndarray-norm %s :axis %d :ord %s)" % (lisp(a), axis, norm_text(o)),
                lambda: np.linalg.norm(a, norm_value(o), axis))
    else:
        o = g.r.choice([None, "fro", 1, -1, 2, -2, "inf", "-inf", "nuc"])
    return ("(nl-ndarray-norm %s :ord %s)" % (lisp(a), norm_text(o)),
            lambda: np.linalg.norm(a, norm_value(o)), 1e-9)


def norm_text(o):
    return "nil" if o is None else ("'%s" % o if isinstance(o, str) else str(o))


def norm_value(o):
    return {"inf": np.inf, "-inf": -np.inf}.get(o, o)


@case
def solving(g):
    n = g.r.randint(1, 6)
    what = g.r.choice(["solve", "solve", "inv", "det", "cholesky", "trace"])
    lead = g.r.choice([(), (), (2,), (0,)])
    if what == "trace":
        a, o = fmat(g), g.r.randint(-3, 3)
        return "(nl-ndarray-trace %s :offset %d)" % (lisp(a), o), lambda: np.trace(a, o)
    a = fmat(g, n, n, lead) + np.eye(n) * g.r.choice([0, 8])
    if g.r.random() < 0.12:
        a = a.copy()
        a[..., :, g.r.randrange(n)] = 0      # exactly singular
    if what == "cholesky":
        a = a @ np.swapaxes(a, -1, -2) + np.eye(n) * g.r.choice([1, -100])
        return call(what, a), lambda: np.linalg.cholesky(a), 1e-8
    if what == "solve":
        shape = g.r.choice([(n,), (n, g.r.randint(0, 3)), lead + (n, 2)])
        b = g.array(shape, "float")
        return call(what, a, b), lambda: np.linalg.solve(a, b), 1e-7
    return call(what, a), lambda: getattr(np.linalg, what)(a), 1e-7


# Factors are only fixed up to signs: products and properties are compared.
ORTHO = "(nl-ndarray-matmul (nl-ndarray-transpose q) q)"


@case
def qr(g):
    m, n = g.r.randint(1, 5), g.r.randint(1, 5)
    a = fmat(g, m, n)
    if g.r.random() < 0.25:
        a[:, g.r.randrange(n)] = 0
    elif g.r.random() < 0.2 and n > 1:
        a[:, 1] = 2 * a[:, 0]
    k = min(m, n)
    complete = g.r.random() < 0.3
    cols = m if complete else k
    return ("(let* ((f (nl-ndarray-qr %s%s)) (q (car f)) (r (cadr f))) (list (nl-ndarray-matmul q r) %s "
            "(nl-ndarray-mul r (nl-ndarray-make '(%d %d) '(%s) 'float))))"
            % (lisp(a), " :complete t" if complete else "", ORTHO, cols, n,
               " ".join("1.0" if j < i else "0.0" for i in range(cols) for j in range(n))),
            lambda: [a, np.eye(cols), np.zeros((cols, n))], 1e-9)


@case
def lu(g):
    n = g.r.randint(1, 5)
    a = fmat(g, n, n)
    if g.r.random() < 0.25:
        a[:, g.r.randrange(n)] = 0
    return ("(let ((f %s)) (list (nl-ndarray-matmul (car f) (nl-ndarray-matmul (cadr f) (nth 2 f)))))"
            % call("lu", a), lambda: [a], 1e-9)


def symmetric(g):
    n = g.r.randint(1, 6)
    a = fmat(g, n, n)
    k = g.r.random()
    if k < 0.2:
        a = np.round(a / 3)          # repeated and zero eigenvalues
    elif k < 0.3:
        a = np.eye(n) * g.r.randint(-2, 2) + np.ones((n, n)) * g.r.choice([0, 1])
    return a + a.T


@case
def eigh(g):
    a = symmetric(g)
    n = len(a)
    low = np.tril(a) + np.triu(g.array((n, n), "float"), 1)
    return ("(let* ((f (nl-ndarray-eigh %s)) (w (car f)) (q (cadr f))) (list w "
            "(nl-ndarray-matmul (nl-ndarray-mul q w) (nl-ndarray-transpose q)) %s))" % (lisp(low), ORTHO),
            lambda: [np.linalg.eigvalsh(a), a, np.eye(n)], 1e-9)


def deficient(g):
    m, n = g.r.randint(1, 6), g.r.randint(1, 6)
    k = g.r.random()
    if k < 0.3:
        r = g.r.randint(0, min(m, n))
        return (np.array(g.array((m, r), "int"), float) @ np.array(g.array((r, n), "int"), float)
                ).reshape(m, n)
    return fmat(g, m, n)


@case
def svd(g):
    a = deficient(g)
    k = min(a.shape)
    s = np.linalg.svd(a, compute_uv=False)
    s[s < 1e-12] = 0
    return ("(let* ((f (nl-ndarray-svd %s)) (q (car f)) (s (cadr f)) (vt (nth 2 f))) (list s "
            "(nl-ndarray-matmul (nl-ndarray-mul q s) vt) %s "
            "(nl-ndarray-matmul vt (nl-ndarray-transpose vt))))" % (lisp(a), ORTHO),
            lambda: [s, a, np.eye(k), np.eye(k)], 1e-9)


@case
def ranks(g):
    a = deficient(g)
    what = g.r.choice(["matrix-rank", "pinv", "cond"])
    if what == "matrix-rank":
        return call(what, a), lambda: np.linalg.matrix_rank(a)
    if what == "pinv":
        return ("(nl-ndarray-pinv %s :rcond 1e-12)" % lisp(a),
                lambda: np.linalg.pinv(a, rcond=1e-12), 1e-7)
    n = g.r.randint(1, 4)
    a = fmat(g, n, n) + np.eye(n) * 9
    o = g.r.choice([None, 2, "fro", 1, "inf"])
    return ("(nl-ndarray-cond %s :ord %s)" % (lisp(a), norm_text(o)),
            lambda: np.linalg.cond(a, norm_value(o)), 1e-8)


@case
def least_squares(g):
    a = deficient(g)
    m, n = a.shape
    b = g.array(g.r.choice([(m,), (m, 2)]), "float")
    if g.r.random() < 0.25:
        x = g.array((g.r.randint(3, 8),), "float")
        y = g.array(x.shape, "float")
        d = g.r.randint(0, 2)
        x = np.arange(len(x)) + x / 100
        return "(nl-ndarray-polyfit %s %s %d)" % (lisp(x), lisp(y), d), lambda: np.polyfit(x, y, d), 1e-7

    def run():
        x, res, rank, s = np.linalg.lstsq(a, b, rcond=None)
        s = s.copy()
        s[s < 1e-12] = 0
        return [x, res.reshape(-1), int(rank), s]
    return call("lstsq", a, b), run, 1e-7

# ---------------------------------------------------------------- random numbers


def draw(g):
    """One draw: (lisp with generator R, function of the NumPy generator)."""
    k = g.r.choice(["sample", "uniform", "integers", "normal", "shuffle", "permutation",
                    "choice", "choice"])
    size = g.r.choice([None, (g.r.randint(0, 5),), (2, 3), (g.r.randint(0, 40),)])
    skey = "" if size is None else " :size %s" % ints(size)
    if k == "sample":
        return ("(nl-ndarray-random-sample r %s)" % ("nil" if size is None else ints(size)),
                lambda s: s.random_sample(size))
    if k == "uniform":
        lo, hi = g.r.uniform(-5, 0), g.r.uniform(0, 5)
        return ("(nl-ndarray-random-uniform r :low %r :high %r%s)" % (lo, hi, skey),
                lambda s: s.uniform(lo, hi, size))
    if k == "integers":
        lo = g.r.choice([0, 0, -7, 5])
        hi = lo + g.r.choice([1, 2, 3, 10, 1000, 2**31, 2**32, 2**32 + 1, 2**40, 2**62])
        return ("(nl-ndarray-random-integers r %d %d%s)" % (lo, hi, skey),
                lambda s: s.randint(lo, hi, size, dtype=np.int64))
    if k == "normal":
        loc, scale = g.r.uniform(-3, 3), g.r.uniform(0, 3)
        return ("(nl-ndarray-random-normal r :loc %r :scale %r%s)" % (loc, scale, skey),
                lambda s: s.normal(loc, scale, size))
    if k == "shuffle":
        a = g.array(lo=1)

        def run(s):
            b = a.copy()
            s.shuffle(b)
            return b
        return "(nl-ndarray-random-shuffle! r %s)" % lisp(a), run
    if k == "permutation":
        n = g.r.randint(0, 30)
        return "(nl-ndarray-random-permutation r %d)" % n, lambda s: s.permutation(n)
    n = g.r.randint(1, 9)
    pool = np.arange(n) if g.r.random() < 0.4 else g.array((n,), g.r.choice(["float", "int"]))
    replace = g.r.random() < 0.5
    if not replace and size is not None and int(np.prod(size)) > n:
        size = (g.r.randint(0, n),)
    skey = "" if size is None else " :size %s" % ints(size)
    text, p = "", None
    if g.r.random() < 0.5:
        w = [g.r.randint(0, 5) for _ in range(n)]
        w[0] += 1
        if not replace:
            need = 1 if size is None else int(np.prod(size))
            w = [x + 1 if i < need else x for i, x in enumerate(w)]
        p = np.array(w, float) / sum(w)
        text = " :p %s" % lisp(p)
    return ("(nl-ndarray-random-choice r %s%s :replace %s%s)"
            % (lisp(pool), skey, "t" if replace else "nil", text),
            lambda s: s.choice(pool, size, replace, p))


@case
def stream(g):
    seed = g.r.choice([0, 1, 42, 2**32 - 1, g.r.randrange(2**32), [1, 2, 3], [2**32 - 1] * 2,
                       [g.r.randrange(2**32) for _ in range(g.r.randint(1, 5))]])
    draws = [draw(g) for _ in range(g.r.randint(1, 6))]
    if g.r.random() < 0.02:
        # Past the 624 words of the state, several times.
        draws.append(("(nl-ndarray-sum (nl-ndarray-random-sample r 2000))",
                      lambda s: math.fsum(s.random_sample(2000))))
    text = ints(seed) if isinstance(seed, list) else str(seed)

    def run():
        s = np.random.RandomState(seed)
        return [f(s) for _, f in draws]
    return ("(let ((r (nl-ndarray-random-state %s))) (list %s))"
            % (text, " ".join("(identity %s)" % d[0] for d in draws)), run, 0.0)

# ---------------------------------------------------------------- input and output


def bytes_array(raw):
    return np.frombuffer(raw, np.uint8).astype(np.int64)


def npy_array(g):
    kind = g.r.choice(["float", "int", "bool"])
    a = g.array(kind=kind, special=True)
    if a.size and g.r.random() < 0.5:
        if kind == "float":
            extreme = [1e308, -1.7976931348623157e308, 5e-324, 2.2250738585072014e-308, 1e-310, 0.1,
                       -0.0, 1.0 / 3.0, g.r.uniform(-1, 1) * 10.0 ** g.r.randint(-320, 300)]
        elif kind == "int":
            extreme = [2**63 - 1, -2**63, -1, 255, 256, g.r.randrange(-2**63, 2**63)]
        else:
            extreme = [True, False]
        for _ in range(3):
            a.flat[g.r.randrange(a.size)] = g.r.choice(extreme)
    big, fortran = g.r.random() < 0.3, g.r.random() < 0.3
    if fortran:
        a = np.asfortranarray(a)
    if big:
        a = a.astype(a.dtype.newbyteorder(">"))
    f = io.BytesIO()
    np.save(f, a)
    return a, f.getvalue(), big, fortran


@case
def npy_write(g):
    a, raw, big, fortran = npy_array(g)
    plain = np.array(a, dtype=a.dtype.newbyteorder("="), order="C")
    return ("(let ((s (nl-ndarray-to-npy-string %s :big-endian %s :fortran-order %s)))"
            " (nl-ndarray-make (list (length s)) (append s nil) 'int))"
            % (lisp(plain), "t" if big else "nil", "t" if fortran else "nil"),
            lambda: bytes_array(raw))


@case
def npy_read(g):
    a, raw, _, _ = npy_array(g)
    if g.r.random() < 0.08:
        raw = raw[:g.r.randrange(len(raw) - 1 if a.size else 12)]
        want = None
    else:
        want = np.array(a, dtype=a.dtype.newbyteorder("="), order="C")

    def run():
        if want is None:
            raise ValueError("cut off")
        return want
    return ("(nl-ndarray-from-npy-string (apply #'unibyte-string '(%s)))" % " ".join(map(str, raw)),
            run, 0.0)


CASE_DIR = tempfile.mkdtemp(prefix="ndarray-check-")
atexit.register(shutil.rmtree, CASE_DIR, True)


@case
def text(g):
    ndim = g.r.choice([1, 2, 2])
    a = g.array(tuple(g.r.randint(1, 4) for _ in range(ndim)), g.r.choice(["float", "int"]), special=True)
    path = os.path.join(CASE_DIR, "t%d.txt" % g.r.randrange(10**12))
    delimiter = g.r.choice([None, ",", ";"])
    d = "" if delimiter is None else ' :delimiter "%s"' % delimiter
    if g.r.random() < 0.5:
        # NumPy writes, the package reads.
        np.savetxt(path, a, delimiter=delimiter or " ", header="made by the check")
        return ('(nl-ndarray-load-text "%s"%s)' % (path, d),
                lambda: np.loadtxt(path, delimiter=delimiter), 0.0)
    # The package writes and reads again; NumPy reads the same file afterwards.
    kind = "" if a.dtype == np.float64 else " :type 'int"

    def run():
        buffer = io.StringIO()
        np.savetxt(buffer, a, fmt="%r" if a.dtype == np.float64 else "%d")
        return np.squeeze(a)
    return ('(progn (nl-ndarray-save-text "%s" %s%s) (nl-ndarray-load-text "%s"%s%s))'
            % (path, lisp(a), d, path, d, kind), run, 0.0)

# ---------------------------------------------------------------- run and compare

RUNNER = r"""
(require 'nl-ndarray)
%s
(defvar check-tamper %s)
(defun check-form (x)
  (cond ((nl-ndarray-p x)
         (list 'a (nl-ndarray-type x) (nl-ndarray-shape x) (append (nl-ndarray-data x) nil)))
        ((consp x) (cons 'l (mapcar #'check-form x)))
        (t (list 's x))))
(defun check-tamper (x)
  (cond ((and (nl-ndarray-p x) (> (nl-ndarray-size x) 0))
         (let ((v (aref (nl-ndarray-data x) 0)))
           (aset (nl-ndarray-data x) 0
                 (cond ((eq v t) :false) ((eq v :false) t)
                       ((and (floatp v) (or (isnan v) (= (abs v) 1.0e+INF))) 1.0)
                       (t (+ v 1))))))
        ((consp x) (setq x (cons (check-tamper (car x)) (cdr x))))
        ((numberp x) (setq x (+ x 1))))
  x)
(defun check-case (i thunk)
  (let ((print-length nil) (print-level nil))
    (princ (format "%%d %%S\n" i
                   (condition-case e
                       (let ((x (funcall thunk)))
                         (when (and check-tamper (= (%% i 7) 0)) (setq x (check-tamper x)))
                         (check-form x))
                     (nl-ndarray-error (list 'e))
                     (error (list 'bug (format "%%S" e))))))))
"""


def parse(text):
    tokens = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in "()":
            tokens.append(c)
            i += 1
        elif c == '"':
            j = i + 1
            while text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            tokens.append(text[i:j + 1])
            i = j + 1
        elif c.isspace():
            i += 1
        else:
            j = i
            while j < n and text[j] not in "() \n":
                j += 1
            tokens.append(text[i:j])
            i = j

    def atom(t):
        if t.endswith("e+INF"):
            return -np.inf if t.startswith("-") else np.inf
        if t.endswith("e+NaN"):
            return np.nan
        if t == "nil":
            return []
        for f in (int, float):
            try:
                return f(t)
            except ValueError:
                pass
        return t

    def read(k):
        if tokens[k] == "(":
            out = []
            k += 1
            while tokens[k] != ")":
                item, k = read(k)
                out.append(item)
            return out, k + 1
        return atom(tokens[k]), k + 1
    return read(0)[0]


def close(x, y, rtol):
    if isinstance(y, (bool, np.bool_)):
        return x == ("t" if y else ":false")
    if isinstance(y, (int, np.integer)):
        return isinstance(x, int) and x == int(y)
    if not isinstance(x, float):
        return False
    y = float(y)
    if math.isnan(y):
        return math.isnan(x)
    if math.isinf(y):
        return x == y
    return abs(x - y) <= rtol * max(1.0, abs(y))


def compare(got, want, rtol):
    """Return None when the parsed Lisp result GOT matches WANT."""
    if isinstance(want, Exception):
        return None if got == ["e"] else "expected an error (%s), got %s" % (want, got)
    if got[0] in ("e", "bug"):
        return "Lisp error %s" % got
    if isinstance(want, (list, tuple)):
        if got[0] != "l" or len(got) - 1 != len(want):
            return "expected %d values, got %s" % (len(want), got)
        for g, w in zip(got[1:], want):
            msg = compare(g, w, rtol)
            if msg:
                return msg
        return None
    want = np.asarray(want)
    if got[0] == "s":
        if want.ndim:
            return "expected an array, got %s" % got
        return None if close(got[1], want[()], rtol) else "got %s want %s" % (got[1], want)
    _, kind, shape, data = got
    if list(shape) != list(want.shape):
        return "shape %s want %s" % (shape, want.shape)
    if kind != tname(want):
        return "type %s want %s" % (kind, tname(want))
    for k, (x, y) in enumerate(zip(data, want.ravel())):
        if not close(x, y, rtol):
            return "element %d: got %s want %s" % (k, x, y)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--impl", default="emacs")
    ap.add_argument("--tamper", action="store_true")
    ap.add_argument("--only")
    args = ap.parse_args()
    g = Gen(args.seed)
    names = [args.only] if args.only else list(CASES)
    cases = []
    for i in range(args.count):
        name = names[i % len(names)]
        made = CASES[name](g)
        expr, thunk = made[0], made[1]
        rtol = made[2] if len(made) > 2 else RTOL
        try:
            want = thunk()
        except Exception as e:  # NumPy refuses it: the package must too.
            want = e
        cases.append((name, expr, want, rtol))
    extra = "".join("(require 'nl-ndarray-%s)\n" % m for m in ("math", "linalg", "random", "io")
                    if os.path.exists(os.path.join(ROOT, "packages/nl-ndarray/src/nl-ndarray-%s.el" % m)))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cases.el")
        with open(path, "w") as f:
            f.write(";;; -*- lexical-binding: t; -*-\n")
            f.write(RUNNER % (extra, "t" if args.tamper else "nil"))
            for i, (_, expr, _, _) in enumerate(cases):
                f.write("(check-case %d (lambda () %s))\n" % (i, expr))
        exe = os.environ.get("EMACS" if args.impl == "emacs" else "NELISP", args.impl)
        src = os.path.join(ROOT, "packages/nl-ndarray/src")
        run = subprocess.run([exe, "-Q", "--batch", "-L", src, "-l", path],
                             capture_output=True, text=True)
    results = {}
    for line in run.stdout.splitlines():
        head, _, rest = line.partition(" ")
        if head.isdigit():
            results[int(head)] = rest
    failures = []
    errors = 0
    for i, (name, expr, want, rtol) in enumerate(cases):
        errors += isinstance(want, Exception)
        if i not in results:
            failures.append((name, expr, "no result"))
            break
        msg = compare(parse(results[i]), want, rtol)
        if msg:
            failures.append((name, expr, msg))
    seen = set()
    for name, expr, msg in failures:
        if name not in seen and len(seen) < 8:
            seen.add(name)
            print("FAIL %s: %s\n  %s" % (name, msg[:200], expr[:int(os.environ.get("NL_SHOW", "300"))]))
    if len(results) < len(cases):
        print(run.stderr[-600:])
    print("%s seed %d: %d cases (%d expect an error), %d failed%s" % (
        args.impl, args.seed, len(cases), errors, len(failures),
        " in " + ",".join(sorted({f[0] for f in failures})) if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
