"""QUBASIC expressions and variables: names and typed values, the
expression grammar and evaluator, PRINT number formatting and PRINT USING,
the string functions, the scope stack, typed variables, arrays and records.
"""

from __future__ import annotations

import ast
import cmath
import copy
import math
import operator
import re
import struct
import time
from collections.abc import ItemsView, Iterable, Iterator, KeysView, MutableMapping, MutableSet, ValuesView
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from itertools import product
from typing import Any, Callable, NamedTuple

from qubasic_core.engine import explain
from qubasic_core.host import LanguageHost

# ---------------------------------------------------------------------------
# Names and values.
#
# Names ignore the case of letters: Total, TOTAL and total are one variable. A
# type suffix makes another name (a$ and a% are two variables)
# unless it repeats the type the bare name already has: x! is x, and after
# DEFINT A-Z k% is k. A NameTable looks names up that way and keeps the
# spelling each was first stored under, so listings show what was written.
#
# Numbers are Python ints and floats. A DOUBLE is a Double, which arithmetic
# carries along and PRINT shows to 16 digits; any other float is a SINGLE,
# shown to seven. A measured qubit's outcome is a Bit.
# ---------------------------------------------------------------------------


class Double(float):
    """A DOUBLE value."""

    __slots__ = ()


class Bit(int):
    """A measured bit, 0 or 1. NOT, AND, OR, XOR, EQV and IMP of measured bits
    are Boolean and give a bit, so NOT m is the other outcome; mixed with an
    ordinary number a bit is that number."""

    __slots__ = ()


class NameTable(dict[str, Any]):
    """A table of BASIC names. `fold` gives the form under which spellings of
    one name meet (lower case, or SymbolState's folding of type suffixes).
    While `written` is a set, it collects the names assigned or deleted."""

    __slots__ = ('_fold', '_index', 'written')

    def __init__(self, items: Any = (), fold: Callable[[str], str] = str.lower) -> None:
        super().__init__()
        self._fold = fold
        self._index: dict[str, str] = {}      # folded name, or a spelling seen -> the key stored
        self.written: set[str] | None = None
        self.update(items)

    def spelling(self, name: str) -> str | None:
        """The key `name` is stored under, or None."""
        if dict.__contains__(self, name):
            return name
        key = self._index.get(name)
        if key is None:
            key = self._index.get(self._fold(name))
            if key is not None:
                self._index[name] = key
        return key

    def __missing__(self, name: str) -> Any:
        key = self.spelling(name)
        if key is None:
            raise KeyError(name)
        return dict.__getitem__(self, key)

    def __contains__(self, name: object) -> bool:
        return dict.__contains__(self, name) or (isinstance(name, str) and self.spelling(name) is not None)

    def __setitem__(self, name: str, value: Any) -> None:
        if not dict.__contains__(self, name):
            key = self.spelling(name)
            if key is None:
                self._index[self._fold(name)] = name
            else:
                name = key
        dict.__setitem__(self, name, value)
        if self.written is not None:
            self.written.add(name)

    def __delitem__(self, name: str) -> None:
        key = self.spelling(name)
        if key is None:
            raise KeyError(name)
        dict.__delitem__(self, key)
        self._index = {k: v for k, v in self._index.items() if v != key}
        if self.written is not None:
            self.written.add(key)

    def get(self, name: str, default: Any = None) -> Any:
        key = self.spelling(name)
        return default if key is None else dict.__getitem__(self, key)

    def pop(self, name: str, *default: Any) -> Any:
        key = self.spelling(name)
        if key is None:
            if default:
                return default[0]
            raise KeyError(name)
        value = dict.__getitem__(self, key)
        del self[key]
        return value

    def setdefault(self, name: str, default: Any = None) -> Any:
        if name not in self:
            self[name] = default
        return self[name]

    def update(self, *items: Any, **named: Any) -> None:
        for name, value in dict(*items, **named).items():
            self[name] = value

    def clear(self) -> None:
        if self.written is not None:
            self.written.update(self)
        super().clear()
        self._index = {}

    def touch(self, name: str) -> None:
        """Count `name` as written: its array or record changed in place."""
        key = self.spelling(name)
        if self.written is not None and key is not None:
            self.written.add(key)

    def since(self, before: NameTable) -> NameTable:
        """`before` with the names in `written` as they are now, or gone."""
        out = before.copy()
        for name in self.written or ():
            out.pop(name, None)
            if name in self:
                out[name] = self[name]
        return out

    def copy(self) -> NameTable:
        out: NameTable = NameTable.__new__(NameTable)
        out._fold, out._index, out.written = self._fold, dict(self._index), None
        dict.update(out, self)
        return out

    def assign(self, other: NameTable) -> None:
        """Take the contents of a table with the same folding."""
        super().clear()
        super().update(other)
        self._index = dict(other._index)

    def reindex(self) -> None:
        """Fold every name again, after the rules of the folding changed."""
        self._index = {}
        for name in self:
            self._index.setdefault(self._fold(name), name)

    def keep(self, names: Any) -> None:
        """Drop every name not in `names`."""
        kept = [(k, v) for k, v in self.items() if k in names] if names else []
        written, self.written = self.written, None
        self.clear()
        if kept:
            self.update(kept)
        self.written = written


class NameSet(MutableSet[str]):
    """A set of BASIC names (see NameTable)."""

    __slots__ = ('_fold', '_names')

    def __init__(self, names: Iterable[str] = (), fold: Callable[[str], str] = str.lower) -> None:
        self._fold = fold
        self._names: dict[str, str] = {}
        for name in names:
            self.add(name)

    def __contains__(self, name: object) -> bool:
        return bool(self._names) and isinstance(name, str) and self._fold(name) in self._names

    def __iter__(self) -> Iterator[str]:
        return iter(self._names.values())

    def __len__(self) -> int:
        return len(self._names)

    def add(self, name: str) -> None:
        self._names.setdefault(self._fold(name), name)

    def discard(self, name: str) -> None:
        self._names.pop(self._fold(name), None)

    def clear(self) -> None:
        self._names.clear()


# The characters CHR$ gives: code page 437, one per byte value.
CP437 = bytes(range(256)).decode('cp437')
_CP437_CODE = {ch: code for code, ch in enumerate(CP437)}


def text_of(data: bytes) -> str:
    """The characters these bytes are in code page 437."""
    return data.decode('cp437')


def bytes_of(text: str) -> bytes:
    """A string as bytes, one a character (? for one outside code page 437)."""
    return text.encode('cp437', errors='replace')


# ---------------------------------------------------------------------------
# QUBASIC expressions: a precedence parser and a tree evaluator.
#
# An expression is tokenized and parsed once (cached by its text) into a small
# tree of tuples, then evaluated against a name resolver, so a loop body or a
# live shot re-evaluates without re-parsing.
#
# Precedence, lowest first::
#
#     IMP   EQV   XOR   OR   AND   NOT
#     comparisons  = == <> != >< < > <= >=   (chained: 0 <= x <= 10)
#     + -   MOD   \ //   * / %   unary - +   ^ (left to right) and ** (right to left)
#     calls name(args), indexing name[args], atoms
#
# Comparisons give -1 for true and 0 for false, and NOT gives -1 for 0 and 0 for
# anything else. AND, OR, XOR, EQV and IMP act on the bits of integers, so they
# also combine those truth values. Among measured bits all six are Boolean (see
# Bit). MOD and \ round their operands to integers (ties to even); MOD takes
# the sign of the dividend and \ truncates toward zero. `//`, `%` and `**`
# keep their Python meanings. LBOUND and UBOUND take an array name, and
# `name()` as a call argument passes the whole array. `a(i).x` reads a field of
# a record element (record variables are names: p.x).
#
# &HD000, $D000 and 0xD000 are hexadecimal, &O17 octal and &B11 binary. A
# number with a # suffix, a D exponent or more than seven digits is a DOUBLE.
# `%` after a number is its suffix unless an operand follows it, as in 7%3.
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<pyint>0[xX][0-9A-Fa-f]+|0[bB][01]+|0[oO][0-7]+)
  | (?P<addr>\$[0-9A-Fa-f]+(?![\w$]))
  | (?P<bin>&[Bb][01]+)
  | (?P<based>&(?:[Hh][0-9A-Fa-f]+|[Oo]?[0-7]+)(?:&|%(?!\s*[\w.("&$]))?)
  | (?P<num>(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?(?:[!\#&]|%(?!\s*[\w.("&$]))?)
  | (?P<field>\.[A-Za-z_]\w*[$%!#&]?)
  | (?P<str>"[^"]*(?:"|$)|'[^']*')
  | (?P<name>[A-Za-z_][\w.]*[$%!#&]?)
  | (?P<filenum>\#)
  | (?P<op>\*\*|//|<=|=<|>=|=>|<>|><|==|!=|[-+*/\\^%=<>(),\[\]])
""", re.VERBOSE)

_WORD_OPS = frozenset({'AND', 'OR', 'NOT', 'XOR', 'EQV', 'IMP', 'MOD'})
_BOUND_FUNCS = frozenset({'LBOUND', 'UBOUND'})
_ADDRESS_FUNCS = frozenset({'VARSEG', 'VARPTR'})
_POINTER_KIND = {'INTEGER': '\x02', 'STRING': '\x03', 'SINGLE': '\x04', 'DOUBLE': '\x08', 'LONG': '\x14'}
_CMP_OPS = frozenset({'=', '==', '<>', '!=', '><', '<', '>', '<=', '>='})
_OP_SPELLINGS = {'=<': '<=', '=>': '>='}
_SINGLE_DIGITS = 7


def based_literal(text: str) -> int:
    """The value of an &H or &O literal (&17 is octal too)."""
    body = text.rstrip('%&')
    letter = body[1].upper()
    return int(body[2:], 16) if letter == 'H' else int(body[2:] if letter == 'O' else body[1:], 8)


def decimal_literal(text: str) -> int | float:
    """The value of a decimal literal, typed by its suffix, exponent and digits."""
    suffix = text[-1] if text[-1] in '!#%&' else ''
    body = text.rstrip('!#%&').lower()
    if not suffix and body.isdigit() or suffix in ('%', '&'):
        return int(body) if body.isdigit() else round_half_even(float(body.replace('d', 'e')))
    value = float(body.replace('d', 'e'))
    digits = body.split('e')[0].split('d')[0].replace('.', '').lstrip('0')
    if suffix == '#' or 'd' in body or not suffix and 'e' not in body and len(digits) > _SINGLE_DIGITS:
        return Double(value)
    return value


def _scan(text: str) -> Iterator[tuple[str, Any, int, int]]:
    """(kind, value, start, end) for each token of an expression."""
    pos, n = 0, len(text)
    before: Any = None
    while pos < n:
        m = _TOKEN.match(text, pos)
        if m is None:
            raise ValueError(f"SYNTAX ERROR: unexpected '{text[pos]}' at column {pos + 1}")
        start, pos = pos, m.end()
        kind = m.lastgroup
        tok = m.group()
        if kind == 'ws':
            continue
        value: Any = tok
        if kind == 'num':
            value = decimal_literal(tok)
        elif kind == 'pyint':
            kind, value = 'num', int(tok, 0)
        elif kind == 'based':
            kind, value = 'num', based_literal(tok)
        elif kind == 'addr':
            kind, value = 'num', int(tok[1:], 16)
        elif kind == 'bin':
            kind, value = 'num', int(tok[2:], 2)
        elif kind == 'str':
            value = tok[1:-1] if len(tok) > 1 and tok[-1] == tok[0] else tok[1:]
        elif kind == 'field':
            value = tok[1:]
        elif kind == 'filenum':
            # INPUT$(n, #f): the # marks a file number in an argument list.
            if before not in (('op', '('), ('op', ',')):
                raise ValueError(f"SYNTAX ERROR: unexpected '#' at column {pos}")
            continue
        elif kind == 'name':
            if tok.upper() in _WORD_OPS:
                kind, value = 'op', tok.upper()
        else:
            value = _OP_SPELLINGS.get(tok, tok)
        before = (kind, value)
        yield str(kind), value, start, pos


def _tokenize(text: str) -> list[tuple[str, Any]]:
    return [(kind, value) for kind, value, _, _ in _scan(text)]


def _adjacent(text: str) -> list[str]:
    """A PRINT item split where one operand directly follows another:
    PRINT "x is" x means PRINT "x is"; x."""
    try:
        tokens = list(_scan(text))
    except ValueError:
        return [text]
    cuts = []
    depth = 0
    for (kind, value, _, _), (nkind, nvalue, start, _) in zip(tokens, tokens[1:]):
        if kind == 'op':
            depth += (value in '([') - (value in ')]')
        ends = kind in ('num', 'str', 'name', 'field') or kind == 'op' and value in (')', ']')
        begins = nkind in ('num', 'str', 'name') or nvalue == '(' and nkind == 'op' and kind in ('num', 'str')
        if depth == 0 and ends and begins and not (kind == 'name' and value.upper() == 'FN'):
            cuts.append(start)
    return [text[a:b].strip() for a, b in zip([0, *cuts], [*cuts, len(text)])]


@lru_cache(maxsize=4096)
def print_items(text: str) -> tuple[tuple[str, str], ...]:
    """A PRINT list as (item, separator after it) pairs. ; and , separate
    items outside quotes and brackets, items written side by side are joined
    as by ;, and the last item's separator is '' when nothing follows it."""
    items: list[tuple[str, str]] = []
    buf = ''
    depth = 0
    quote: str | None = None

    def close(sep: str) -> None:
        parts = _adjacent(buf.strip())
        items.extend((part, ';') for part in parts[:-1])
        items.append((parts[-1], sep))

    for ch in text:
        if quote:
            buf += ch
            if ch == quote:
                quote = None
        elif ch in ('"', "'"):
            quote = ch
            buf += ch
        elif ch in ';,' and depth == 0:
            close(ch)
            buf = ''
        else:
            depth = max(0, depth + (ch in '([') - (ch in ')]'))
            buf += ch
    if buf.strip():
        close('')
    return tuple(items)


class _Parser:
    """Recursive-descent parser over the token list (one level per precedence)."""

    def __init__(self, tokens: list[tuple[str, Any]], text: str) -> None:
        self.toks = tokens
        self.i = 0
        self.text = text

    def peek(self) -> tuple[str, Any] | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take_op(self, *ops: str) -> str | None:
        t = self.peek()
        if t is not None and t[0] == 'op' and t[1] in ops:
            self.i += 1
            return t[1]
        return None

    def expect(self, op: str) -> None:
        if self.take_op(op) is None:
            got = self.peek()
            raise ValueError(f"SYNTAX ERROR: expected '{op}'"
                             + (f" before '{got[1]}'" if got else " at end"))

    def parse(self) -> tuple:
        node = self.imp()
        extra = self.peek()
        if extra is not None:
            raise ValueError(f"SYNTAX ERROR: unexpected '{extra[1]}' in {self.text!r}")
        return node

    def _left_assoc(self, sub: Callable[[], tuple], ops: tuple[str, ...]) -> tuple:
        node = sub()
        while True:
            op = self.take_op(*ops)
            if op is None:
                return node
            node = ('bin', op, node, sub())

    def imp(self) -> tuple:
        return self._left_assoc(self.eqv, ('IMP',))

    def eqv(self) -> tuple:
        return self._left_assoc(self.xor, ('EQV',))

    def xor(self) -> tuple:
        return self._left_assoc(self.or_, ('XOR',))

    def or_(self) -> tuple:
        return self._left_assoc(self.and_, ('OR',))

    def and_(self) -> tuple:
        return self._left_assoc(self.not_, ('AND',))

    def not_(self) -> tuple:
        if self.take_op('NOT'):
            return ('not', self.not_())
        return self.cmp()

    def cmp(self) -> tuple:
        first = self.add()
        ops, rest = [], []
        while True:
            t = self.peek()
            if t is None or t[0] != 'op' or t[1] not in _CMP_OPS:
                break
            self.i += 1
            ops.append(t[1])
            rest.append(self.add())
        if not ops:
            return first
        return ('cmp', tuple(ops), (first, *rest))

    def add(self) -> tuple:
        return self._left_assoc(self.mod, ('+', '-'))

    def mod(self) -> tuple:
        return self._left_assoc(self.idiv, ('MOD',))

    def idiv(self) -> tuple:
        return self._left_assoc(self.mul, ('\\', '//'))

    def mul(self) -> tuple:
        return self._left_assoc(self.unary, ('*', '/', '%'))

    def unary(self) -> tuple:
        if self.take_op('NOT'):            # x * NOT y: an operand may start with NOT
            return ('not', self.not_())
        op = self.take_op('-', '+')
        if op is not None:
            return ('neg', self.unary()) if op == '-' else self.unary()
        return self.power()

    def power(self) -> tuple:
        node = self.postfix()
        while True:
            op = self.take_op('^', '**')
            if op is None:
                return node
            if op == '**':                 # Python: right to left
                return ('bin', '**', node, self.unary())
            if self.take_op('-'):          # 2^-1
                exponent = ('neg', self.postfix())
            else:
                self.take_op('+')
                exponent = self.postfix()
            node = ('bin', '^', node, exponent)

    def postfix(self) -> tuple:
        t = self.peek()
        if t is None:
            raise ValueError("SYNTAX ERROR: expression ends early")
        if t[0] == 'name':
            self.i += 1
            name = t[1]
            nxt = self.peek()
            # FN name(...) calls a DEF FN function
            if name.upper() == 'FN' and nxt is not None and nxt[0] == 'name':
                self.i += 1
                name = 'FN' + nxt[1]
                nxt = self.peek()
            if nxt == ('op', '('):
                self.i += 1
                return self.fields(('call', name, self.args(')')))
            if nxt == ('op', '['):
                self.i += 1
                return self.fields(('index', name, self.args(']')))
            return ('name', name)
        return self.atom()

    def fields(self, node: tuple) -> tuple:
        """Field accesses after an element: a(i).x, a(i).pos.x."""
        while True:
            t = self.peek()
            if t is None or t[0] != 'field':
                return node
            self.i += 1
            node = ('field', node, t[1])

    def args(self, close: str) -> tuple:
        if self.take_op(close):
            return ()
        items = [self.imp()]
        while self.take_op(','):
            items.append(self.imp())
        self.expect(close)
        return tuple(items)

    def atom(self) -> tuple:
        t = self.peek()
        assert t is not None
        self.i += 1
        if t[0] == 'num':
            return ('num', t[1])
        if t[0] == 'str':
            return ('str', t[1])
        if t == ('op', '('):
            node = self.imp()
            self.expect(')')
            return ('value', node) if node[0] in ('name', 'call', 'field') else node
        raise ValueError(f"SYNTAX ERROR: unexpected '{t[1]}' in {self.text!r}")


@lru_cache(maxsize=16384)
def parse(text: str) -> tuple:
    """The expression tree for `text` (cached); raises ValueError on bad syntax."""
    text = text.strip()
    if not text:
        raise ValueError("EMPTY EXPRESSION")
    return _Parser(_tokenize(text), text).parse()


# ── Operators ───────────────────────────────────────────────────────────

def round_half_even(x: Any) -> int:
    """A number converted to an integer (by CINT, integer variables, MOD, \\
    and the bitwise operators): to the nearest integer, ties
    to the even one, so 2.5 is 2 and 3.5 is 4."""
    if isinstance(x, int) and not isinstance(x, bool):
        return x
    f = float(x)
    if f != f or f in (math.inf, -math.inf):
        raise ValueError("OVERFLOW")
    return int(round(f))


def _as_int(x: Any) -> int:
    """A BASIC number as an integer for the bitwise operators."""
    if isinstance(x, int):
        return int(x)
    if isinstance(x, str):
        raise ValueError("TYPE MISMATCH: NOT, AND, OR, XOR, EQV and IMP need numbers")
    try:
        return round_half_even(x)
    except TypeError:
        return 1 if x else 0


def _logic(fn: Callable[[int, int], int]) -> Callable[[Any, Any], int]:
    """A bitwise operator, Boolean between two measured bits."""
    def op(a: Any, b: Any) -> int:
        r = fn(_as_int(a), _as_int(b))
        return Bit(r & 1) if type(a) is Bit and type(b) is Bit else r
    return op


def _not(x: Any) -> int:
    """True (-1) for 0 and false (0) for anything else; the other outcome for
    a measured bit."""
    _numeric('NOT', x, x)
    return Bit(x ^ 1) if type(x) is Bit else 0 if x else -1


def _round_int(x: Any) -> int:
    return round_half_even(x)


def _numeric(op: str, a: Any, b: Any) -> None:
    if isinstance(a, str) or isinstance(b, str):
        raise ValueError(f"TYPE MISMATCH: '{op}' needs numbers")


def _add(a: Any, b: Any) -> Any:
    if isinstance(a, str) != isinstance(b, str):
        raise ValueError("TYPE MISMATCH: cannot add a string and a number")
    return a + b


def _sub(a: Any, b: Any) -> Any:
    _numeric('-', a, b)
    return a - b


def _mul(a: Any, b: Any) -> Any:
    _numeric('*', a, b)
    return a * b


def _div(a: Any, b: Any) -> Any:
    _numeric('/', a, b)
    try:
        return a / b
    except ZeroDivisionError:
        raise ValueError("DIVISION BY ZERO") from None


def _idiv(a: Any, b: Any) -> int:
    _numeric('\\', a, b)
    ia, ib = _round_int(a), _round_int(b)
    if ib == 0:
        raise ValueError("DIVISION BY ZERO")
    q = abs(ia) // abs(ib)
    return q if (ia >= 0) == (ib > 0) else -q


def _floordiv(a: Any, b: Any) -> Any:
    _numeric('//', a, b)
    try:
        return a // b
    except ZeroDivisionError:
        raise ValueError("DIVISION BY ZERO") from None


def _pymod(a: Any, b: Any) -> Any:
    _numeric('%', a, b)
    try:
        return a % b
    except ZeroDivisionError:
        raise ValueError("DIVISION BY ZERO") from None


def _mod(a: Any, b: Any) -> int:
    _numeric('MOD', a, b)
    ia, ib = _round_int(a), _round_int(b)
    if ib == 0:
        raise ValueError("DIVISION BY ZERO")
    return int(math.fmod(ia, ib))


def _caret(a: Any, b: Any) -> Any:
    """a ^ b, a floating-point number."""
    return _pow(float(a) if isinstance(a, int) else a, b)


def _pow(a: Any, b: Any) -> Any:
    _numeric('^', a, b)
    try:
        r = a ** b
    except ZeroDivisionError:
        raise ValueError("DIVISION BY ZERO") from None
    except OverflowError:
        raise ValueError("OVERFLOW") from None
    if isinstance(r, complex):
        raise ValueError("ILLEGAL FUNCTION CALL: negative number to a fractional power")
    return r


_BINARY: dict[str, Callable[[Any, Any], Any]] = {
    '+': _add, '-': _sub, '*': _mul, '/': _div, '\\': _idiv, '//': _floordiv,
    '%': _pymod, 'MOD': _mod, '^': _caret, '**': _pow,
    'AND': _logic(operator.and_),
    'OR': _logic(operator.or_),
    'XOR': _logic(operator.xor),
    'EQV': _logic(lambda a, b: ~(a ^ b)),
    'IMP': _logic(lambda a, b: ~a | b),
}


def _same_single(a: Any, b: Any) -> bool:
    """Whether two numbers, neither a DOUBLE, are one number in single
    precision. Whole numbers are always told apart."""
    if type(a) is Double or type(b) is Double or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return False
    return (math.isclose(a, b, rel_tol=1.2e-7) and not (float(a).is_integer() and float(b).is_integer())
            and single(a) == single(b))


def compare(op: str, a: Any, b: Any) -> bool:
    """a op b. A SINGLE holds the number evaluated, but compares to single
    precision, so .1 + .2 = .3."""
    if isinstance(a, str) != isinstance(b, str):
        raise ValueError("TYPE MISMATCH: cannot compare a string and a number")
    if isinstance(a, str) and not (a.isascii() and b.isascii()):        # by the characters' CHR$ codes
        a, b = ([_CP437_CODE.get(ch, 256 + ord(ch)) for ch in text] for text in (a, b))
    if (type(a) is float or type(b) is float) and a != b and _same_single(a, b):
        b = a
    if op in ('=', '=='):
        return a == b
    if op in ('<>', '!=', '><'):
        return a != b
    if op == '<':
        return a < b
    if op == '>':
        return a > b
    if op == '<=':
        return a <= b
    return a >= b


def evaluate(node: tuple, names: Any) -> Any:
    """Evaluate a parsed expression. `names` resolves identifiers:
    name(n), call(n, args, nodes), index(n, args) and bound(LBOUND|UBOUND, n,
    args), and may offer length(node), the size LEN gives a variable of fixed
    size."""
    kind = node[0]
    if kind == 'num' or kind == 'str':
        return node[1]
    if kind == 'name':
        return names.name(node[1])
    if kind == 'value':                    # (x): what x holds, not x itself
        return evaluate(node[1], names)
    if kind == 'bin':
        a, b = evaluate(node[2], names), evaluate(node[3], names)
        r = _BINARY[node[1]](a, b)
        return Double(r) if type(r) is float and (type(a) is Double or type(b) is Double) else r
    if kind == 'call':
        args = node[2]
        if node[1].upper() in _BOUND_FUNCS and args and args[0][0] == 'name':
            return names.bound(node[1].upper(), args[0][1],
                               [evaluate(a, names) for a in args[1:]])
        if node[1].upper() in _ADDRESS_FUNCS and len(args) == 1 and args[0][0] == 'call' and hasattr(names, 'address'):
            return names.address(node[1].upper(), args[0][1], [evaluate(a, names) for a in args[0][2]])
        if node[1].upper() == 'VARPTR$' and len(args) == 1 and args[0][0] in ('name', 'call') and hasattr(names, 'pointer'):
            return names.pointer(args[0][1], [evaluate(a, names) for a in args[0][2]] if args[0][0] == 'call' else None)
        if (node[1].upper() == 'LEN' and len(args) == 1 and args[0][0] in ('name', 'call', 'field')
                and hasattr(names, 'length')):
            size = names.length(args[0])
            if size is not None:
                return size
        return names.call(node[1], [_argument(a, names) for a in args], args)
    if kind == 'field':
        rec = evaluate(node[1], names)
        if not isinstance(rec, dict):
            raise ValueError(f"TYPE MISMATCH: .{node[2]} needs a record")
        key = node[2].lower()
        if key not in rec:
            raise ValueError(f"ELEMENT NOT DEFINED: .{node[2]}")
        return rec[key]
    if kind == 'neg':
        v = evaluate(node[1], names)
        if isinstance(v, str):
            raise ValueError("TYPE MISMATCH: cannot negate a string")
        return Double(-v) if type(v) is Double else -v
    if kind == 'cmp':
        ops, operands = node[1], node[2]
        left = evaluate(operands[0], names)
        for op, operand in zip(ops, operands[1:]):
            right = evaluate(operand, names)
            if not compare(op, left, right):
                return 0
            left = right
        return -1
    if kind == 'not':
        return _not(evaluate(node[1], names))
    if kind == 'index':
        return names.index(node[1], [evaluate(a, names) for a in node[2]])
    raise ValueError(f"UNSUPPORTED EXPRESSION: {kind}")


def _argument(node: tuple, names: Any) -> Any:
    """A call argument: `a()` names a whole array (passed by reference to a
    procedure) when the resolver knows the array; anything else is a value."""
    if node[0] == 'call' and not node[2]:
        ref = getattr(names, 'array_ref', None)
        if ref is not None:
            whole = ref(node[1])
            if whole is not None:
                return whole
    return evaluate(node, names)


def names_in(node: tuple) -> set[str]:
    """Every identifier an expression reads (variables and called names)."""
    found: set[str] = set()

    def walk(n: tuple) -> None:
        kind = n[0]
        if kind == 'name':
            found.add(n[1])
        elif kind in ('call', 'index'):
            found.add(n[1])
            for a in n[2]:
                walk(a)
        elif kind == 'bin':
            walk(n[2])
            walk(n[3])
        elif kind in ('neg', 'not', 'field', 'value'):
            walk(n[1])
        elif kind == 'cmp':
            for a in n[2]:
                walk(a)
    walk(node)
    return found


# ---------------------------------------------------------------------------
# QUBASIC number formatting: PRINT, STR$ and PRINT USING.
#
# PRINT and STR$ show a SINGLE to seven significant digits and a DOUBLE to 16,
# with no leading zero before the decimal point (.5, -.25) and whole values
# without a point. An exponent (1E+20, 1D+20 for a DOUBLE) stands in for digits
# past those before the point, and below .0001 for more than seven decimals, 15
# for a DOUBLE (.000025 but 1.1E-07). Integers print in full.
#
# PRINT USING's formats are made of:
#
#     #       digit position              .       decimal point
#     ,       thousands separator (left of the point, also a digit position)
#     +       sign, at the start or the end of the field
#     -       trailing minus for negative values (end of the field)
#     **      fill leading space with *        $$     floating dollar sign
#     **$     both                             ^^^^   exponent (^^^^^ for 3 digits)
#     !       first character of a string      &      the whole string
#     \  \    the first n characters (n = 2 + the spaces between)
#     _       print the next character literally
#
# A number too wide for its field prints as % followed by the number. When
# there are more values than fields the format starts over.
# ---------------------------------------------------------------------------

def _is_int(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return hasattr(v, 'dtype') and getattr(v, 'ndim', 1) == 0 and v.dtype.kind in 'iu'


def number_text(v: Any) -> str:
    """The digits PRINT shows for a number (sign included, no padding)."""
    if _is_int(v):
        return str(int(v))
    f = float(v)
    if -1e7 < f < 1e7 and f.is_integer():
        return str(int(f))
    if f != f or f in (math.inf, -math.inf):
        return str(f)
    double = type(v) is Double
    places = 16 if double else 7
    mant, exp = f"{abs(f):.{places - 1}e}".split('e')
    digits, e = mant.replace('.', '').rstrip('0'), int(exp)
    sign = '-' if f < 0 else ''
    if e >= places or e < -4 and len(digits) - 1 - e > (15 if double else 7):
        point = '.' + digits[1:] if len(digits) > 1 else ''
        return f"{sign}{digits[0]}{point}{'D' if double else 'E'}{'-' if e < 0 else '+'}{abs(e):02d}"
    if e < 0:
        return f"{sign}.{'0' * (-e - 1)}{digits}"
    whole, rest = digits[:e + 1].ljust(e + 1, '0'), digits[e + 1:]
    return f"{sign}{whole}.{rest}" if rest else sign + whole


def single(x: float) -> float:
    """The 32-bit number nearest x, or x where none is near (out of its range)."""
    try:
        return struct.unpack('<f', struct.pack('<f', x))[0] or x
    except OverflowError:
        return x


def print_text(v: Any) -> str:
    """A number as PRINT shows it: a leading space in place of a plus sign and
    a trailing space."""
    text = number_text(v)
    return ('' if text.startswith('-') else ' ') + text + ' '


def str_text(v: Any) -> str:
    """STR$: the digits with a leading space for a non-negative value."""
    text = number_text(v)
    return text if text.startswith('-') else ' ' + text


# ── PRINT USING ─────────────────────────────────────────────────────────

class _NumField:
    __slots__ = ('width', 'lead_plus', 'star', 'dollar', 'int_pos', 'comma',
                 'point', 'decimals', 'exp', 'trail')

    def __init__(self) -> None:
        self.width = 0
        self.lead_plus = False
        self.star = False
        self.dollar = False
        self.int_pos = 0
        self.comma = False
        self.point = False
        self.decimals = 0
        self.exp = 0
        self.trail: str | None = None


class _StrField:
    __slots__ = ('kind', 'width')

    def __init__(self, kind: str, width: int) -> None:
        self.kind = kind          # '!', '&' or '\\'
        self.width = width


def _parse_number(fmt: str, i: int) -> tuple[_NumField, int] | None:
    """A numeric field starting at fmt[i], or None if none starts there."""
    n = len(fmt)
    f = _NumField()
    start = i
    if fmt.startswith('+', i):
        f.lead_plus = True
        i += 1
    if fmt.startswith('**$', i):
        f.star = f.dollar = True
        f.int_pos += 2
        i += 3
    elif fmt.startswith('**', i):
        f.star = True
        f.int_pos += 2
        i += 2
    elif fmt.startswith('$$', i):
        f.dollar = True
        f.int_pos += 1
        i += 2
    body = i
    while i < n and fmt[i] in '#,':
        if fmt[i] == ',':
            f.comma = True
        f.int_pos += 1
        i += 1
    if i < n and fmt[i] == '.' and (i + 1 < n and fmt[i + 1] == '#' or i > body
                                    or f.star or f.dollar):
        f.point = True
        i += 1
        while i < n and fmt[i] == '#':
            f.decimals += 1
            i += 1
    if not (f.int_pos or f.decimals or f.star or f.dollar):
        return None
    if i == body and not f.point and not (f.star or f.dollar):
        return None
    if fmt.startswith('^^^^^', i):
        f.exp = 5
        i += 5
    elif fmt.startswith('^^^^', i):
        f.exp = 4
        i += 4
    if not f.lead_plus and i < n and fmt[i] in '+-':
        f.trail = fmt[i]
        i += 1
    f.width = i - start
    return f, i


def _tokens(fmt: str) -> list[Any]:
    """The format split into literal text and fields."""
    out: list[Any] = []
    lit: list[str] = []
    i, n = 0, len(fmt)

    def flush() -> None:
        if lit:
            out.append(''.join(lit))
            lit.clear()

    while i < n:
        ch = fmt[i]
        if ch == '_' and i + 1 < n:
            lit.append(fmt[i + 1])
            i += 2
            continue
        if ch in '!&':
            flush()
            out.append(_StrField(ch, 1 if ch == '!' else 0))
            i += 1
            continue
        if ch == '\\':
            j = i + 1
            while j < n and fmt[j] == ' ':
                j += 1
            if j < n and fmt[j] == '\\':
                flush()
                out.append(_StrField('\\', j - i + 1))
                i = j + 1
                continue
        if ch in '#.+*$':
            parsed = _parse_number(fmt, i)
            if parsed is not None:
                flush()
                out.append(parsed[0])
                i = parsed[1]
                continue
        lit.append(ch)
        i += 1
    flush()
    return out


def _round_text(x: float, decimals: int) -> str:
    q = Decimal(1).scaleb(-decimals)
    return format(Decimal(repr(abs(x))).quantize(q, rounding=ROUND_HALF_UP), 'f')


def _group(digits: str) -> str:
    out = []
    for k, ch in enumerate(reversed(digits)):
        if k and k % 3 == 0:
            out.append(',')
        out.append(ch)
    return ''.join(reversed(out))


def _render_number(f: _NumField, value: Any) -> str:
    if isinstance(value, str):
        raise ValueError("TYPE MISMATCH: PRINT USING number field given a string")
    x = float(value)
    neg = x < 0
    if f.exp:
        k = f.int_pos - (0 if (f.lead_plus or f.trail) else 1)
        k = max(k, 0)
        if x == 0:
            e = 0
        else:
            e = math.floor(math.log10(abs(x))) + (1 if k == 0 else 1 - k)
        mant = abs(x) / (10.0 ** e)
        text = _round_text(mant, f.decimals)
        if float(text) >= 10.0 ** k and x != 0:
            e += 1
            text = _round_text(abs(x) / (10.0 ** e), f.decimals)
        int_part, _, frac = text.partition('.')
        if k == 0:
            int_part = ''
        edigits = f.exp - 2
        etext = f"E{'-' if e < 0 else '+'}{str(abs(e)).rjust(edigits, '0')}"
        digits = int_part + ('.' + frac if f.point else '') + etext
    else:
        text = _round_text(x, f.decimals)
        int_part, _, frac = text.partition('.')
        if f.comma:
            int_part = _group(int_part)
        if int_part == '0' and f.int_pos == 0:
            int_part = ''
        digits = int_part + ('.' + frac if f.point else '')
    lead = ''
    trail = ''
    if f.trail == '+':
        trail = '-' if neg else '+'
    elif f.trail == '-':
        trail = '-' if neg else ' '
    elif f.lead_plus:
        lead = '-' if neg else '+'
    elif neg:
        lead = '-'
    core = lead + ('$' if f.dollar else '') + digits + trail
    if len(core) > f.width:
        return '%' + core
    return ('*' if f.star else ' ') * (f.width - len(core)) + core


def _render_string(f: _StrField, value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("TYPE MISMATCH: PRINT USING string field given a number")
    if f.kind == '&':
        return value
    return value[:f.width].ljust(f.width)


def next_column(col: int, text: str) -> int:
    """The cursor column after writing `text` from column `col`."""
    nl = text.rfind('\n')
    return len(text) - nl - 1 if nl >= 0 else col + len(text)


def format_using(fmt: str, values: list[Any]) -> str:
    """PRINT USING output for `values` under format `fmt` (see the module
    docstring)."""
    toks = _tokens(fmt)
    fields = [t for t in toks if not isinstance(t, str)]
    if not fields:
        if values:
            raise ValueError("ILLEGAL FUNCTION CALL: PRINT USING format has no field")
        return fmt
    out: list[str] = []
    k = 0
    while True:
        for t in toks:
            if isinstance(t, str):
                out.append(t)
                continue
            if k >= len(values):
                return ''.join(out)
            v = values[k]
            k += 1
            out.append(_render_number(t, v) if isinstance(t, _NumField) else _render_string(t, v))
        if k >= len(values):
            return ''.join(out)


# ---------------------------------------------------------------------------
# QUBASIC string support — string variables, functions, and operations.
# ---------------------------------------------------------------------------

def _count(n: Any, what: str) -> int:
    k = round_half_even(n)
    if k < 0:
        raise ValueError(f"ILLEGAL FUNCTION CALL: {what} needs a non-negative count")
    return k


def _left(s: str, n: float) -> str:
    return s[:_count(n, 'LEFT$')]


def _right(s: str, n: float) -> str:
    k = _count(n, 'RIGHT$')
    return s[-k:] if k > 0 else ''


def _mid(s: str, start: float, length: float | None = None) -> str:
    i = round_half_even(start)
    if i < 1:
        raise ValueError("ILLEGAL FUNCTION CALL: MID$ start must be 1 or more")
    i -= 1  # 1-based in BASIC
    return s[i:] if length is None else s[i:i + _count(length, 'MID$')]


def _instr(*args: Any) -> int:
    """INSTR([start,] haystack$, needle$): 1-based position, 0 when absent."""
    if len(args) == 3:
        start, haystack, needle = args
        begin = round_half_even(start)
        if begin < 1:
            raise ValueError("ILLEGAL FUNCTION CALL: INSTR start must be 1 or more")
    elif len(args) == 2:
        (haystack, needle), begin = args, 1
    else:
        raise ValueError("INSTR takes ([start,] string, substring)")
    if begin > len(haystack):
        return 0
    pos = haystack.find(needle, begin - 1)
    return pos + 1 if pos >= 0 else 0


def _asc(s: str) -> int:
    """ASC: the code of the first character in code page 437 (in Unicode for a
    character outside it)."""
    if not s:
        raise ValueError("ILLEGAL FUNCTION CALL: ASC needs a character")
    return _CP437_CODE.get(s[0], ord(s[0]))


def _chr_fn(n: Any) -> str:
    """CHR$: the character of a code: 0-255 in code page 437, above that Unicode."""
    code = round_half_even(n)
    if 0 <= code < 256:
        return CP437[code]
    if not 256 <= code < 0x110000:
        raise ValueError(f"ILLEGAL FUNCTION CALL: CHR$({code})")
    return chr(code)


def _str_fn(n: float) -> str:
    # BASIC reserves a leading space for the sign of a non-negative number,
    # so STR$(42) is " 42", STR$(-5) is "-5" and STR$(.5) is " .5".
    return str_text(n)


_RE_VAL_NUMBER = re.compile(r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d+)?')


def _val_fn(s: str) -> float:
    """VAL: the number at the start of a string. Blanks are ignored,
    &H/&O/&B prefixes read hex/octal/binary, and reading stops
    at the first character that cannot continue a number (VAL("12ab") = 12)."""
    if not isinstance(s, str):
        raise ValueError("TYPE MISMATCH: VAL takes a string")
    t = re.sub(r'[ \t\n\r]', '', s)
    m = re.match(r'&(?:[Hh][0-9A-Fa-f]+|[Oo]?[0-7]+)&?', t)
    if m:
        return Double(based_literal(m.group()))
    m = re.match(r'&[Bb]([01]+)', t)
    if m:
        return Double(int(m.group(1), 2))
    m = _RE_VAL_NUMBER.match(t)
    return Double(m.group().replace('d', 'e').replace('D', 'E')) if m else Double(0)


def _unsigned(n: Any) -> int:
    """An integer as HEX$ and OCT$ show it: a negative one as its 32-bit
    two's complement."""
    v = round_half_even(n)
    return v if v >= 0 else v & 0xFFFFFFFF


def _hex_fn(n: float) -> str:
    return format(_unsigned(n), 'X')


def _oct_fn(n: float) -> str:
    return format(_unsigned(n), 'o')


def _bin_fn(n: float) -> str:
    return format(_unsigned(n), 'b')


def _len_fn(x: Any) -> float:
    if isinstance(x, str):
        return float(len(x))
    if isinstance(x, (list, tuple)):
        return float(len(x))
    return float(len(str(x)))


def _space(n: float) -> str:
    return ' ' * _count(n, 'SPACE$')


def _string_fn(n: float, c: Any) -> str:
    """STRING$(n, code) or STRING$(n, "x"): n copies of one character."""
    k = _count(n, 'STRING$')
    if isinstance(c, str):
        if not c:
            raise ValueError("ILLEGAL FUNCTION CALL: STRING$ needs a character")
        return c[0] * k
    return _chr_fn(c) * k


_UPPER = {c: c - 32 for c in range(ord('a'), ord('z') + 1)}
_LOWER = {c: c + 32 for c in range(ord('A'), ord('Z') + 1)}


def _mk(fmt: str, name: str) -> Any:
    """MKI$/MKL$/MKS$/MKD$: a number as the bytes a file holds (one character each)."""
    def mk(x: float) -> str:
        v = int(round(float(x))) if fmt in ('<h', '<i') else float(x)
        try:
            return text_of(struct.pack(fmt, v))
        except struct.error:
            raise ValueError(f"OVERFLOW: {name}({x})") from None
    return mk


def _cv(fmt: str, name: str) -> Any:
    """CVI/CVL/CVS/CVD: the number a MKx$ string holds."""
    size = struct.calcsize(fmt)

    def cv(s: str) -> float:
        if not isinstance(s, str) or len(s) < size:
            raise ValueError(f"ILLEGAL FUNCTION CALL: {name} needs {size} characters")
        value = struct.unpack(fmt, bytes_of(s[:size]))[0]
        return Double(value) if fmt == '<d' else value
    return cv


def _mksmbf(x: float) -> str:
    """MKSMBF$: a number as MBF (pre-IEEE) single precision."""
    if float(x) == 0:
        return '\x00' * 4
    b = struct.pack('<f', float(x))
    exp = (((b[3] & 0x7F) << 1) | (b[2] >> 7)) + 2
    if exp > 255:
        raise ValueError(f"OVERFLOW: MKSMBF$({x})")
    return text_of(bytes([b[0], b[1], (b[2] & 0x7F) | (b[3] & 0x80), exp]))


def _cvsmbf(s: str) -> float:
    """CVSMBF: the number an MBF single holds."""
    if not isinstance(s, str) or len(s) < 4:
        raise ValueError("ILLEGAL FUNCTION CALL: CVSMBF needs 4 characters")
    m = bytes_of(s[:4])
    if m[3] == 0:
        return 0.0
    exp = m[3] - 2
    return float(struct.unpack('<f', bytes([m[0], m[1], ((exp << 7) & 0x80) | (m[2] & 0x7F),
                                            (m[2] & 0x80) | (exp >> 1)]))[0])


def _mkdmbf(x: float) -> str:
    """MKDMBF$: a number as MBF (pre-IEEE) double precision."""
    if float(x) == 0:
        return '\x00' * 8
    bits = struct.unpack('<Q', struct.pack('<d', float(x)))[0]
    exp = ((bits >> 52) & 0x7FF) - 894
    if not 0 < exp < 256:
        raise ValueError(f"OVERFLOW: MKDMBF$({x})")
    body = ((bits & ((1 << 52) - 1)) << 3) | ((bits >> 63) << 55)
    return text_of(body.to_bytes(7, 'little') + bytes([exp]))


def _cvdmbf(s: str) -> float:
    """CVDMBF: the number an MBF double holds."""
    if not isinstance(s, str) or len(s) < 8:
        raise ValueError("ILLEGAL FUNCTION CALL: CVDMBF needs 8 characters")
    raw = bytes_of(s[:8])
    if raw[7] == 0:
        return Double(0)
    body = int.from_bytes(raw[:7], 'little')
    bits = (((body >> 55) & 1) << 63) | ((raw[7] + 894) << 52) | ((body & ((1 << 55) - 1)) >> 3)
    return Double(struct.unpack('<d', struct.pack('<Q', bits))[0])


def _no_address(name: str) -> Any:
    def fn(*_: Any) -> float:
        raise ValueError(f"ILLEGAL FUNCTION CALL: {name} (QUBASIC variables have no memory address)")
    return fn


# Functions that return strings (names ending in $)
STRING_FUNCS: dict[str, Any] = {
    'LEFT$': _left, 'RIGHT$': _right, 'MID$': _mid,
    'CHR$': _chr_fn, 'STR$': _str_fn, 'HEX$': _hex_fn, 'OCT$': _oct_fn, 'BIN$': _bin_fn,
    'UCASE$': lambda s: s.translate(_UPPER), 'LCASE$': lambda s: s.translate(_LOWER),
    'LTRIM$': lambda s: s.lstrip(' '), 'RTRIM$': lambda s: s.rstrip(' '),
    'SPACE$': _space, 'STRING$': _string_fn,
    'MKI$': _mk('<h', 'MKI$'), 'MKL$': _mk('<i', 'MKL$'), 'MKS$': _mk('<f', 'MKS$'),
    'MKD$': _mk('<d', 'MKD$'), 'MKSMBF$': _mksmbf, 'MKDMBF$': _mkdmbf,
}

# Functions that take/return mixed types
MIXED_FUNCS: dict[str, Any] = {
    'ASC': _asc, 'VAL': _val_fn, 'INSTR': _instr, 'LEN': _len_fn,
    'CVI': _cv('<h', 'CVI'), 'CVL': _cv('<i', 'CVL'), 'CVS': _cv('<f', 'CVS'),
    'CVD': _cv('<d', 'CVD'), 'CVSMBF': _cvsmbf, 'CVDMBF': _cvdmbf,
    'VARPTR': _no_address('VARPTR'), 'VARSEG': _no_address('VARSEG'), 'SADD': _no_address('SADD'),
    'VARPTR$': _no_address('VARPTR$'),              # VARPTR$ of a variable: _Names.pointer
    # No joystick, light pen or device-control channel is attached.
    'STICK': lambda n=0: 0, 'STRIG': lambda n=0: 0, 'PEN': lambda n=0: 0, 'IOCTL$': lambda n=0: '',
}


class StringMixin(LanguageHost):
    """String variable and function support for the terminal."""

    def _eval_string_expr(self, expr: str, run_vars: MutableMapping[str, Any] | None = None) -> str | float:
        """Evaluate an expression that may return a string or a number.

        Uses the shared expression engine, so concatenation (``"a" + "b"``),
        string functions (``LEFT$(s$, 3)``) and string variables resolve to
        their values, and a string result keeps its type.
        """
        expr = expr.strip()
        if run_vars is not None:
            return self._safe_eval(expr, extra_ns=run_vars)
        return self._safe_eval(expr)

    def cmd_let_str(self, name: str, expr: str) -> None:
        """Assign a string value to a string variable."""
        val = self._store_var(name, self._eval_string_expr(expr))
        self.io.writeln(f"{name} = {val!r}" if isinstance(val, str) else f"{name} = {val}")


# ---------------------------------------------------------------------------
# QUBASIC variable scope — the run's view of the variable table.
# ---------------------------------------------------------------------------

class Scope(MutableMapping[str, Any]):
    """The variables a running program reads and writes.

    A view over the terminal's variable table: reads and writes go straight
    to it, so a SUB or FUNCTION that swaps the table for its own locals (see
    SubroutineMixin) is seen by every statement that holds this view. Deleting a name
    that is not there does nothing.
    """

    def __init__(self, persistent: NameTable) -> None:
        self._persistent = persistent

    @property
    def table(self) -> NameTable:
        """The variable table behind the view."""
        return self._persistent

    def __getitem__(self, name: str) -> Any:
        return self._persistent[name]

    def __setitem__(self, name: str, value: Any) -> None:
        self._persistent[name] = value

    def __delitem__(self, name: str) -> None:
        self._persistent.pop(name, None)

    def __iter__(self) -> Iterator[str]:
        return iter(self._persistent)

    def __len__(self) -> int:
        return len(self._persistent)

    def __contains__(self, name: object) -> bool:
        return name in self._persistent

    def get(self, name: str, default: Any = None) -> Any:
        return self._persistent.get(name, default)

    def keys(self) -> KeysView[str]:
        return self._persistent.keys()

    def items(self) -> ItemsView[str, Any]:
        return self._persistent.items()

    def values(self) -> ValuesView[Any]:
        return self._persistent.values()


# ---------------------------------------------------------------------------
# QUBASIC variables and arrays: types, records, declarations and storage.
#
# A name's suffix fixes its type (% INTEGER, & LONG, ! SINGLE, # DOUBLE,
# $ STRING); otherwise `DIM name AS <type>` or a
# DEFINT/DEFLNG/DEFSNG/DEFDBL/DEFSTR letter range does; otherwise the name is
# SINGLE. INTEGER and LONG values round on assignment (ties to even) and
# overflow outside 16 and 32 bits; SINGLE and DOUBLE hold the evaluated number,
# so an angle keeps its precision, and a SINGLE is compared and shown to single
# precision; a STRING holds text, and a `STRING * n` holds exactly n characters
# (padded with spaces, or cut).
#
# A TYPE block declares a record type; its fields take any of those types or
# another record type:
#
#     TYPE Point
#         x AS SINGLE
#         label AS STRING * 8
#     END TYPE
#     DIM p AS Point, path(1 TO 10) AS Point
#     p.x = 1.5: path(3).label = "start"
#
# A record variable holds a Record (a dict of field values that knows its
# type); `p = q` copies a whole record of the same type.
#
# Arrays are declared by `DIM name(bounds) [AS type]`, each bound an
# expression `hi` (lower bound from OPTION BASE) or `lo TO hi`, several
# declarations to a DIM. Subscripts round to integers and are checked against
# the declared bounds. An array used without DIM is created on first use: one
# dimension grows as it is written, several dimensions get 0 (or OPTION BASE)
# to 10 each. LBOUND and UBOUND report the bounds, and REDIM PRESERVE keeps
# each element under its subscripts. CONST names a value that cannot be
# assigned again.
#
# PI, TAU, E, SQRT2, TRUE and FALSE have values until a program uses the name
# itself: one that assigns to e has an ordinary variable e from its first line.
# ---------------------------------------------------------------------------

SUFFIX_KIND = {'%': 'INTEGER', '&': 'LONG', '!': 'SINGLE', '#': 'DOUBLE', '$': 'STRING'}
TYPE_NAMES = frozenset({'INTEGER', 'LONG', 'SINGLE', 'DOUBLE', 'STRING'})
# Field types the TYPE command has always taken, as the types they mean.
_TYPE_ALIASES = {'FLOAT': 'DOUBLE', 'QUBIT': 'INTEGER'}
_INT_RANGE = {'INTEGER': (-32768, 32767), 'LONG': (-2 ** 31, 2 ** 31 - 1)}
_DEF_KIND = {'DEFINT': 'INTEGER', 'DEFLNG': 'LONG', 'DEFSNG': 'SINGLE',
             'DEFDBL': 'DOUBLE', 'DEFSTR': 'STRING'}
IMPLICIT_UPPER = 10            # an undeclared multi-dimensional array spans base..10
MAX_RECORD_DEPTH = 16

_RE_DEFTYPE = re.compile(r'(DEFINT|DEFLNG|DEFSNG|DEFDBL|DEFSTR)\s+(.+)$', re.IGNORECASE)
_RE_DECL = re.compile(r'([A-Za-z_][\w.]*[$%!#&]?)\s*(?:\((.*)\))?\s*'
                      r'(?:AS\s+([A-Za-z_]\w*)(?:\s*\*\s*(\d+))?)?\s*$', re.IGNORECASE)
_RE_LVALUE = re.compile(r'\s*([A-Za-z_][\w.]*[$%!#&]?)\s*'
                        r'(?:\((.*)\)((?:\s*\.\s*[A-Za-z_]\w*[$%!#&]?)*))?\s*$')
_RE_BOUND = re.compile(r'(.+?)\s+TO\s+(.+)$', re.IGNORECASE)


class Record(dict):
    """A record value: field name (lower case) -> value, with its TYPE name."""

    def __init__(self, type_name: str, fields: dict | None = None) -> None:
        super().__init__(fields or {})
        self.type_name = type_name

    def __deepcopy__(self, memo: dict) -> Record:
        return Record(self.type_name, {k: copy.deepcopy(v, memo) for k, v in self.items()})


class RawFloat(float):
    """A SINGLE or DOUBLE that is not a number, with the bytes it stands for:
    GET stores a picture's bytes in an array whatever numbers they make."""

    __slots__ = ('raw',)
    raw: bytes

    def __new__(cls, value: float, raw: bytes) -> RawFloat:
        self = super().__new__(cls, value)
        self.raw = raw
        return self


# How an element lies in memory.
ELEMENT_FORMAT = {'INTEGER': 'h', 'LONG': 'i', 'SINGLE': 'f', 'DOUBLE': 'd'}


class BasicArray(list[Any]):
    """An array's elements, row by row, with how it was declared: the lower
    bound and the size of each dimension (None for an array that grows as it
    is written) and its element type from DIM ... AS."""

    __slots__ = ('lows', 'sizes', 'type')

    def __init__(self, data: Iterable[Any] = (), lows: list[int] | None = None,
                 sizes: list[int] | None = None, type: str | None = None) -> None:
        super().__init__(data)
        self.lows = lows
        self.sizes = sizes
        self.type = type

    def copy(self) -> BasicArray:
        return BasicArray(self, self.lows, self.sizes, self.type)


def snapshot(table: NameTable) -> NameTable:
    """A copy of a variable or array table that the program's later changes
    do not reach: its arrays and records are copied too."""
    out = table.copy()
    for name, value in table.items():
        if isinstance(value, Record):
            out[name] = copy.deepcopy(value)
        elif isinstance(value, list):
            array = value.copy()
            if array and isinstance(array[0], Record):
                array[:] = [copy.deepcopy(record) for record in array]
            out[name] = array
    return out


def _memory_places(array: list[Any], start: int, count: int) -> Any:
    """Where elements start, start + 1, ... of an array's memory are in it: in
    memory the first subscript changes fastest."""
    sizes = getattr(array, 'sizes', None)
    if sizes is None or len(sizes) == 1:
        return range(start, start + count)
    places = []
    for m in range(start, start + count):
        at = 0
        for k in range(len(sizes) - 1, 0, -1):          # the last subscript is the slowest
            step = math.prod(sizes[:k])
            sub, m = divmod(m, step)
            at += sub * math.prod(sizes[k + 1:])
        places.append(at + m * math.prod(sizes[1:]))
    return places


def array_bytes(array: list[Any], kind: str, offset: int, count: int) -> bytes:
    """`count` bytes of an array's memory from byte `offset`."""
    code = ELEMENT_FORMAT[kind]
    size = struct.calcsize('<' + code)
    first, last = offset // size, (offset + count - 1) // size
    out = bytearray()
    for at in _memory_places(array, first, last - first + 1):
        value = array[at] if at < len(array) else 0
        out += value.raw if type(value) is RawFloat else struct.pack('<' + code, value)
    skip = offset - first * size
    return bytes(out[skip:skip + count])


def store_bytes(array: list[Any], kind: str, offset: int, data: bytes) -> None:
    """Put bytes into an array's memory from byte `offset`."""
    if not data:
        return
    code = ELEMENT_FORMAT[kind]
    size = struct.calcsize('<' + code)
    first, last = offset // size, (offset + len(data) - 1) // size
    start = first * size
    whole = bytearray(array_bytes(array, kind, start, (last - first + 1) * size))
    whole[offset - start:offset - start + len(data)] = data
    places = _memory_places(array, first, last - first + 1)
    if getattr(array, 'sizes', None) is None and last >= len(array):
        array.extend([0] * (last + 1 - len(array)))
    elif max(places) >= len(array):
        raise ValueError("ILLEGAL FUNCTION CALL: the array is too small")
    for k, at in enumerate(places):
        raw = bytes(whole[k * size:(k + 1) * size])
        value = struct.unpack('<' + code, raw)[0]
        if code in 'fd':
            value = RawFloat(value, raw) if value != value else Double(value) if code == 'd' else value
        array[at] = value


def _offset(lows: list[int], sizes: list[int], subs: tuple[int, ...]) -> int:
    """The position of an element among the rows of its array."""
    at = 0
    for low, size, sub in zip(lows, sizes, subs):
        at = at * size + sub - low
    return at


class LValue(NamedTuple):
    """An assignable reference: a variable (name, record paths included), an
    array element (subs), or a field of a record element (field)."""
    name: str
    subs: list | None = None
    field: str | None = None


class ArrayRef(NamedTuple):
    """A whole array passed to a procedure (`Sort values()`), by reference."""
    name: str


def type_text(name: str, length: str | int | None = None) -> str:
    """A declared type in canonical form: 'INTEGER', 'STRING*8', 'POINT'."""
    word = _TYPE_ALIASES.get(name.upper(), name.upper())
    return f"STRING*{int(length)}" if length and word == 'STRING' else word


def fixed_length(kind: str) -> int:
    """n for a 'STRING*n' kind, else 0."""
    return int(kind.split('*', 1)[1]) if kind.startswith('STRING*') else 0


def is_string_kind(kind: str) -> bool:
    return kind == 'STRING' or kind.startswith('STRING*')


def letter_ranges(spec: str) -> list[str]:
    """Letters named by a DEFtype list such as 'A-C, X, I-N'."""
    letters: list[str] = []
    for part in spec.replace(' ', '').split(','):
        if not part:
            continue
        m = re.fullmatch(r'([A-Za-z])(?:-([A-Za-z]))?', part)
        if not m:
            raise ValueError(f"SYNTAX ERROR: bad letter range '{part}'")
        lo = m.group(1).upper()
        hi = (m.group(2) or m.group(1)).upper()
        if hi < lo:
            lo, hi = hi, lo
        letters.extend(chr(c) for c in range(ord(lo), ord(hi) + 1))
    return letters


_PLAIN_NAMES: dict[str, str] = {}      # a name without a type suffix -> its lower case, which it always folds to


class SymbolState:
    """How the program's names are declared: variable types (DIM AS) and
    DEFtype letter ranges, CONSTs, SHARED globals, OPTION BASE, TYPE
    definitions and DEF FN functions. It also makes the variable and array
    tables, whose names fold by those types."""

    def __init__(self) -> None:
        self.var_types: NameTable = NameTable()                # name -> declared type (DIM x AS ...)
        self.deftypes: dict[str, str] = {}                     # first letter -> type (DEFINT and the rest)
        self.consts: NameSet = NameSet(fold=self.fold)
        self.shared: NameSet = NameSet(fold=self.fold)         # DIM SHARED and COMMON SHARED names
        self.hidden: frozenset[str] = frozenset()              # built-in constants the program uses as variables
        self.option_base: int = 0
        self.types: dict[str, list[tuple[str, str]]] = {}      # TYPE name -> (field, type)
        self.pending_type: dict | None = None                  # a TYPE block being entered
        self.fns: dict[str, dict[str, Any]] = {}               # DEF FN functions

    def forget(self) -> None:
        """No declarations: what a run starts with."""
        self.var_types.clear()
        self.consts.clear()
        self.shared.clear()
        self.deftypes.clear()
        self.hidden = frozenset()

    def _fold_as(self, name: str, declared: Callable[[str], str | None]) -> str:
        plain = _PLAIN_NAMES.get(name)
        if plain is not None:
            return plain
        low = name.lower()
        kind = SUFFIX_KIND.get(low[-1:])
        if kind is None:
            _PLAIN_NAMES[name] = low
            return low
        base = low[:-1]
        return base if (declared(base) or self.deftypes.get(base[:1].upper(), 'SINGLE')).split('*')[0] == kind else low

    def fold(self, name: str) -> str:
        """The one form of a variable's spellings: lower case, without a type
        suffix that repeats the bare name's own type."""
        return self._fold_as(name, self.var_types.get)

    def variable_table(self) -> NameTable:
        return NameTable(fold=self.fold)

    def array_table(self) -> NameTable:
        table = NameTable(fold=lambda name: self._fold_as(name, lambda base: getattr(table.get(base), 'type', None)))
        return table


class VariableMixin(LanguageHost):
    """Typed variables, records, CONST, DIM/REDIM/ERASE and array storage."""

    def _reset_declarations(self, prog: Any = None) -> None:
        """Forget the last run's declarations, then apply the program's
        DEFtype statements (they hold for the whole program, wherever they
        sit), its TYPE blocks and the built-in constants whose names it uses
        for variables."""
        self.symbols.forget()
        self.symbols.hidden = frozenset(getattr(prog, 'constant_variables', ()))
        for text in prog.texts if prog is not None else ():
            m = _RE_DEFTYPE.match(text.strip())
            if m:
                kind = _DEF_KIND[m.group(1).upper()]
                for letter in letter_ranges(m.group(2)):
                    self.symbols.deftypes[letter] = kind
        for name, fields in getattr(prog, 'types', {}).items():
            self.symbols.types[name] = list(fields)
        self.variables.reindex()
        self.arrays.reindex()

    # ── Types ────────────────────────────────────────────────────────

    def _kind(self, name: str) -> str:
        """The type of a variable name: INTEGER, LONG, SINGLE, DOUBLE, STRING,
        STRING*n or a TYPE name (a record field's own type for p.x)."""
        if name[-1:] in SUFFIX_KIND:
            return SUFFIX_KIND[name[-1]]
        if '.' in name:
            base, path = name.split('.', 1)
            rec = self.variables.get(base)
            if isinstance(rec, Record):
                return self._path_kind(rec.type_name, path)
        declared = self.symbols.var_types.get(name)
        if declared:
            return declared
        return self.symbols.deftypes.get(name[:1].upper(), 'SINGLE')

    def _type_fields(self, type_name: str) -> list[tuple[str, str]]:
        fields = self.symbols.types.get(type_name.upper())
        if fields is None:
            raise ValueError(f"UNDEFINED TYPE: {type_name}")
        return fields

    def _field_kind(self, type_name: str, field: str) -> str:
        for fname, ftype in self._type_fields(type_name):
            if fname.lower() == field.lower():
                return type_text(*ftype.split('*', 1)) if '*' in ftype else type_text(ftype)
        raise ValueError(f"ELEMENT NOT DEFINED: {type_name}.{field}")

    def _path_kind(self, type_name: str, path: str) -> str:
        """The type a field path (x, or pos.x) reaches from a record type."""
        kind = type_name
        for part in path.split('.'):
            kind = self._field_kind(kind, part)
        return kind

    def _new_record(self, type_name: str, depth: int = 0) -> Record:
        if depth > MAX_RECORD_DEPTH:
            raise ValueError(f"TYPE {type_name} contains itself")
        rec = Record(type_name.upper())
        for fname, _ in self._type_fields(type_name):
            rec[fname.lower()] = self._default_of_kind(self._field_kind(type_name, fname),
                                                       depth + 1)
        return rec

    def _default_of_kind(self, kind: str, depth: int = 0) -> Any:
        if kind in self.symbols.types:
            return self._new_record(kind, depth)
        if is_string_kind(kind):
            return ' ' * fixed_length(kind)
        return 0 if kind in _INT_RANGE else Double(0) if kind == 'DOUBLE' else 0.0

    def _default_value(self, name: str, kind: str | None = None) -> Any:
        return self._default_of_kind(kind or self._kind(name))

    def _coerce(self, name: str, value: Any, kind: str | None = None) -> Any:
        """`value` converted for storage in variable `name` (or an element of
        array `name`), raising TYPE MISMATCH or OVERFLOW."""
        kind = kind or self._kind(name)
        if kind in self.symbols.types:
            if not (isinstance(value, Record) and value.type_name == kind):
                raise ValueError(f"TYPE MISMATCH: '{name}' holds a {kind} record")
            return copy.deepcopy(value)
        if isinstance(value, Record):
            raise ValueError(f"TYPE MISMATCH: '{name}' is not a {value.type_name} record")
        if is_string_kind(kind):
            if not isinstance(value, str):
                raise ValueError(f"TYPE MISMATCH: '{name}' holds a string")
            n = fixed_length(kind)
            return value[:n].ljust(n) if n else value
        if isinstance(value, str):
            raise ValueError(f"TYPE MISMATCH: '{name}' is numeric; use '{name.rstrip('%&!#')}$' "
                             f"for strings")
        if type(value) is Bit or type(value) is RawFloat and kind not in _INT_RANGE:
            return value
        if kind in _INT_RANGE:
            v = round_half_even(value)
            lo, hi = _INT_RANGE[kind]
            if not lo <= v <= hi:
                raise ValueError(f"OVERFLOW: {v} does not fit {kind} '{name}'")
            return v
        try:
            return Double(value) if kind == 'DOUBLE' else float(value)
        except TypeError:
            try:
                from qiskit.circuit import ParameterExpression
            except ImportError:
                raise
            if isinstance(value, ParameterExpression):
                return value
            raise

    # ── Records ──────────────────────────────────────────────────────

    @staticmethod
    def _record_get(rec: Any, path: str) -> Any:
        """The value at field path `path` (x, or pos.x) of a record."""
        for part in path.split('.'):
            if not isinstance(rec, Record):
                raise ValueError(f"TYPE MISMATCH: .{part} needs a record")
            key = part.lower()
            if key not in rec:
                raise ValueError(f"ELEMENT NOT DEFINED: {rec.type_name}.{part}")
            rec = rec[key]
        return rec

    def _record_set(self, rec: Record, path: str, value: Any) -> Any:
        """Assign field path `path` of a record (typed); returns the stored value."""
        parts = path.split('.')
        for part in parts[:-1]:
            rec = self._record_get(rec, part)
        if not isinstance(rec, Record):
            raise ValueError(f"TYPE MISMATCH: .{parts[-1]} needs a record")
        kind = self._field_kind(rec.type_name, parts[-1])
        v = self._coerce(f"{rec.type_name}.{parts[-1]}", value, kind)
        rec[parts[-1].lower()] = v
        return v

    def _record_of(self, name: str, run_vars: Any = None) -> tuple[Record, str] | None:
        """(record, field path) when `name` is a field of a record variable."""
        if '.' not in name:
            return None
        base, path = name.split('.', 1)
        source = run_vars if run_vars is not None and base in run_vars else self.variables
        rec = source.get(base)
        return (rec, path) if isinstance(rec, Record) else None

    def _store_var(self, name: str, value: Any, run_vars: Any = None) -> Any:
        """Assign a scalar variable or a record field with type conversion;
        returns the stored value."""
        self._assert_assignable(name)
        field = self._record_of(name, run_vars)
        if field is not None:
            if self.variables.written is not None:
                self.variables.touch(name.split('.', 1)[0])
            return self._record_set(field[0], field[1], value)
        v = self._coerce(name, value)
        if run_vars is not None and run_vars is not self.variables:
            run_vars[name] = v
        self.variables[name] = v
        return v

    # ── CONST and DEFtype ────────────────────────────────────────────

    def _stmt_const(self, stmt: str, run_vars: Any) -> bool:
        """CONST name = value [, ...]; assigning to one is an error."""
        m = re.match(r'CONST\s+(.+)$', stmt, re.IGNORECASE)
        if not m:
            return False
        for decl in self._split_arg_list(m.group(1)):
            dm = re.match(r'([A-Za-z_][\w.]*[$%!#&]?)\s*=\s*(.+)$', decl)
            if not dm:
                raise ValueError(f"SYNTAX ERROR: CONST {decl}")
            name = dm.group(1)
            value = self._safe_eval(dm.group(2), extra_ns=run_vars)
            if name[-1:] in SUFFIX_KIND:
                value = self._coerce(name, value)
            self.symbols.consts.add(name)
            if run_vars is not None and run_vars is not self.variables:
                run_vars[name] = value
            self.variables[name] = value
        return True

    @staticmethod
    def _stmt_deftype(stmt: str) -> bool:
        """DEFINT/DEFLNG/DEFSNG/DEFDBL/DEFSTR take effect for the whole program
        when it starts (see _reset_declarations); the statement itself only
        has to parse."""
        m = _RE_DEFTYPE.match(stmt.strip())
        if not m:
            return False
        letter_ranges(m.group(2))
        return True

    # ── DIM / REDIM / ERASE ──────────────────────────────────────────

    def _bound_pair(self, spec: str, run_vars: Any) -> tuple[int, int]:
        m = _RE_BOUND.match(spec.strip())
        if m:
            lo = round_half_even(self._safe_eval(m.group(1), extra_ns=run_vars))
            hi = round_half_even(self._safe_eval(m.group(2), extra_ns=run_vars))
        else:
            lo = self.symbols.option_base
            hi = round_half_even(self._safe_eval(spec, extra_ns=run_vars))
        if hi < lo:
            raise ValueError(f"SUBSCRIPT OUT OF RANGE: bounds {lo} TO {hi}")
        return lo, hi

    def _check_type(self, typ: str) -> None:
        if typ not in TYPE_NAMES and typ not in self.symbols.types and not typ.startswith('STRING*'):
            raise ValueError(f"UNDEFINED TYPE: {typ}")

    def _make_array(self, name: str, bounds: str, typ: str | None, run_vars: Any,
                    preserve: bool = False) -> None:
        pairs = [self._bound_pair(b, run_vars) for b in self._split_arg_list(bounds)]
        if not pairs:
            raise ValueError(f"SYNTAX ERROR: DIM {name}() needs bounds")
        lows = [lo for lo, _ in pairs]
        sizes = [hi - lo + 1 for lo, hi in pairs]
        total = 1
        for s in sizes:
            total *= s
        if total > 50_000_000:
            raise ValueError(f"OUT OF MEMORY: {name} would hold {total} elements")
        if typ is not None:
            self._check_type(typ)
        kind = typ or self._kind(name)
        if kind in self.symbols.types:
            array = BasicArray((self._new_record(kind) for _ in range(total)), lows, sizes, typ)
        else:
            array = BasicArray([self._default_of_kind(kind)] * total, lows, sizes, typ)
        if preserve and name in self.arrays:
            self._carry_over(name, self.arrays[name], array)
        self.arrays[name] = array

    def _array_shape(self, array: Any) -> tuple[list[int], list[int]]:
        """(lower bounds, sizes) of an array; one that grows spans what it holds."""
        if getattr(array, 'sizes', None) is None:
            return [self.symbols.option_base], [len(array)]
        return array.lows, array.sizes

    def _carry_over(self, name: str, old: Any, new: BasicArray) -> None:
        """REDIM PRESERVE: the elements whose subscripts both arrays have."""
        lows, sizes = self._array_shape(old)
        new_lows, new_sizes = self._array_shape(new)
        if len(sizes) != len(new_sizes):
            raise ValueError(f"WRONG NUMBER OF DIMENSIONS: {name} has {len(sizes)}")
        spans = [range(max(a, c), min(a + b, c + d)) for a, b, c, d in zip(lows, sizes, new_lows, new_sizes)]
        run = spans.pop()
        for outer in product(*spans) if run else ():
            at, to = _offset(lows, sizes, (*outer, run[0])), _offset(new_lows, new_sizes, (*outer, run[0]))
            new[to:to + len(run)] = old[at:at + len(run)]

    def _array_kind(self, name: str) -> str:
        return getattr(self.arrays.get(name), 'type', None) or self._kind(name)

    def _try_exec_dim(self, stmt: str, run_vars: Any = None) -> bool:
        """DIM [SHARED] decl[, decl ...] — arrays, typed scalars and records."""
        m = re.match(r'DIM\s+(SHARED\s+)?(.+)$', stmt.strip(), re.IGNORECASE)
        if not m:
            return False
        shared = bool(m.group(1))
        for decl in self._split_arg_list(m.group(2)):
            dm = _RE_DECL.match(decl)
            if not dm:
                raise ValueError(f"SYNTAX ERROR: DIM {decl}")
            name, bounds = dm.group(1), dm.group(2)
            typ = type_text(dm.group(3), dm.group(4)) if dm.group(3) else None
            if shared:
                self.symbols.shared.add(name)
            if bounds is not None and bounds.strip():
                if not self._is_static_array(name):       # a STATIC array is dimensioned once
                    self._make_array(name, bounds, typ, run_vars)
                continue
            if typ is not None:
                self._check_type(typ)
                suffix = SUFFIX_KIND.get(name[-1:])
                if suffix and suffix != typ.split('*')[0]:
                    raise ValueError(f"DUPLICATE DEFINITION: '{name}' AS {typ}")
                self.symbols.var_types[name] = typ
            current = self.variables.get(name)
            if typ is not None and typ in self.symbols.types:
                same = isinstance(current, Record) and current.type_name == typ
                value: Any = current if same else self._new_record(typ)
            elif current is None:
                value = self._default_value(name)
            else:
                try:
                    value = self._coerce(name, current)
                except ValueError:
                    value = self._default_value(name)
            self.variables[name] = value
            if run_vars is not None and run_vars is not self.variables:
                run_vars[name] = value
        return True

    def _try_exec_redim(self, stmt: str, run_vars: Any = None) -> bool:
        """REDIM [SHARED] [PRESERVE] name(bounds) [AS type][, ...] — plain
        REDIM clears, PRESERVE keeps the existing elements."""
        m = re.match(r'REDIM\s+((?:(?:PRESERVE|SHARED)\s+)*)(.+)$', stmt.strip(), re.IGNORECASE)
        if not m:
            return False
        preserve = 'PRESERVE' in m.group(1).upper()
        for decl in self._split_arg_list(m.group(2)):
            dm = _RE_DECL.match(decl)
            if not dm or not dm.group(2):
                raise ValueError(f"SYNTAX ERROR: REDIM {decl}")
            if 'SHARED' in m.group(1).upper():
                self.symbols.shared.add(dm.group(1))
            typ = (type_text(dm.group(3), dm.group(4)) if dm.group(3)
                   else getattr(self.arrays.get(dm.group(1)), 'type', None))
            self._make_array(dm.group(1), dm.group(2), typ, run_vars, preserve=preserve)
        return True

    def _try_exec_erase(self, stmt: str) -> bool:
        """ERASE name[, name ...] — every element back to 0 or ""; the bounds
        stay until the array is dimensioned again."""
        m = re.match(r'ERASE\s+(.+)$', stmt.strip(), re.IGNORECASE)
        if not m:
            return False
        for name in (n.strip() for n in m.group(1).split(',')):
            if name in self.arrays:
                self._erase_array(name)
        return True

    def _erase_array(self, name: str) -> None:
        array = self.arrays[name]
        if getattr(array, 'sizes', None) is None:       # never dimensioned: it starts again
            del self.arrays[name]
            return
        self.arrays.touch(name)
        kind = self._array_kind(name)
        array[:] = ([self._new_record(kind) for _ in array] if kind in self.symbols.types
                    else [self._default_of_kind(kind)] * len(array))

    # ── Element access ───────────────────────────────────────────────

    def _assert_an_array(self, name: str) -> None:
        """Refuse NAME(...) where the program puts nothing into an array of
        that name: it is a function that does not exist, not zeros."""
        from qubasic_core.parser import BASIC_STATEMENTS, RE_IMPLICIT_ASSIGN, CallStmt
        prog = self._compiled()
        fold = self.symbols.fold
        if prog.arrays is None:
            prog.arrays = set()
            for text, parsed in zip(prog.texts, prog.stmts):
                code = ''.join(part if k % 2 == 0 else '""' for k, part in enumerate(text.split('"')))
                word = code.split(None, 1)[0].upper().split('(')[0] if code.split() else ''
                target = re.match(r'\s*(?:LET\s+)?([A-Za-z_][\w.]*[$%!#&]?)\s*\(', code, re.IGNORECASE)
                if target and RE_IMPLICIT_ASSIGN.match(re.sub(r'^\s*LET\s+', '', code, flags=re.IGNORECASE)):
                    prog.arrays.add(fold(target.group(1)))
                if word in _FILLS_ARRAYS or isinstance(parsed, CallStmt) or word not in BASIC_STATEMENTS and '->' in code:
                    prog.arrays.update(map(fold, re.findall(r'([A-Za-z_][\w.]*[$%!#&]?)\s*\(', code)))
                    prog.arrays.update(map(fold, re.findall(r'->\s*([A-Za-z_]\w*[$%!#&]?)', code)))
        if fold(name) in prog.arrays:
            return
        up = name.upper()
        if up in ('MEASURE', 'MEAS'):
            raise ValueError(f"{up} is a statement and gives no value: MEAS q -> b measures qubit q into the variable b")
        from difflib import get_close_matches
        near = get_close_matches(up, [*_builtin_table(self._SAFE_FUNCS), *_ZERO_ARG], n=1, cutoff=0.6)
        raise ValueError(f"NOT A FUNCTION: {name}" + (f" (did you mean {near[0]}?)" if near else
                                                       f"; an array of that name needs DIM {name}(...)"))

    def _assert_own_array(self, name: str) -> None:
        """Refuse an array a procedure neither declares nor shares when the main
        program has one of the name: it would silently be another, empty one."""
        scopes = self.procs.scopes
        if scopes and name in scopes[0].arrays:
            raise ValueError(f"SUBSCRIPT OUT OF RANGE: {name}() is the main program's array: SHARED {name}() "
                             f"uses it here, DIM {name}(...) makes a separate one")

    def _array_flat_index(self, name: str, indices: list, *, for_write: bool = False) -> int:
        """Flat (row-major) position of an element; creates an undeclared
        array on first use, and lengthens one that grows to be written past
        its end (see the module docstring)."""
        base = self.symbols.option_base
        if name not in self.arrays:
            self._assert_own_array(name)
            if len(indices) > 1:
                sizes = [IMPLICIT_UPPER - base + 1] * len(indices)
                self.arrays[name] = BasicArray([self._default_value(name)] * math.prod(sizes),
                                               [base] * len(indices), sizes)
            else:
                self.arrays[name] = BasicArray()
        data = self.arrays[name]
        subs = tuple(round_half_even(i) for i in indices)
        if getattr(data, 'sizes', None) is None and len(subs) == 1:
            at = subs[0] - base
            if at < 0 or at >= len(data) and not for_write and subs[0] > IMPLICIT_UPPER:
                raise ValueError(f"SUBSCRIPT OUT OF RANGE: {name}({subs[0]})")
            if at >= len(data) and for_write:
                kind = self._array_kind(name)
                data.extend(self._default_of_kind(kind) for _ in range(at + 1 - len(data)))
            return at
        lows, sizes = self._array_shape(data)
        if len(subs) != len(sizes):
            raise ValueError(f"WRONG NUMBER OF DIMENSIONS: {name} has {len(sizes)}")
        if not all(low <= sub < low + size for low, size, sub in zip(lows, sizes, subs)):
            raise ValueError(f"SUBSCRIPT OUT OF RANGE: {name}({', '.join(map(str, subs))})")
        return _offset(lows, sizes, subs)

    def _array_read(self, name: str, indices: list) -> Any:
        """Element of a BASIC array (OPTION BASE and declared bounds applied;
        several indices address a multi-dimensional array)."""
        at = self._array_flat_index(name, indices)
        data = self.arrays[name]
        return data[at] if at < len(data) else self._default_of_kind(self._array_kind(name))

    def _array_write(self, name: str, indices: list, value: Any, field: str | None = None) -> None:
        """Assign an element of array `name`, or field path `field` of a record element."""
        self._assert_assignable(name)
        idx = self._array_flat_index(name, indices, for_write=True)
        if self.arrays.written is not None:
            self.arrays.touch(name)
        if field:
            elem = self.arrays[name][idx]
            if not isinstance(elem, Record):
                raise ValueError(f"TYPE MISMATCH: {name}() elements are not records")
            self._record_set(elem, field, value)
            return
        self.arrays[name][idx] = self._coerce(name, value, self._array_kind(name))

    def _memory_index(self, name: str, subs: list) -> tuple[Any, int, str]:
        """(array, byte offset, element type) of an element in its array's
        memory, the array created when the program did not declare it."""
        if name not in self.arrays:
            self.arrays[name] = BasicArray()
        self.arrays.touch(name)
        array, kind = self.arrays[name], self._array_kind(name)
        if kind not in ELEMENT_FORMAT:
            raise ValueError(f"TYPE MISMATCH: {name}() does not hold numbers")
        lows, sizes = self._array_shape(array)
        places = [round_half_even(s) - low for s, low in zip(subs, lows)] or [0] * len(sizes)
        if len(places) != len(sizes) or any(p < 0 for p in places):
            raise ValueError(f"SUBSCRIPT OUT OF RANGE: {name}({', '.join(map(str, subs))})")
        at = sum(p * math.prod(sizes[:k]) for k, p in enumerate(places))
        return array, at * struct.calcsize('<' + ELEMENT_FORMAT[kind]), kind

    def _array_bound(self, fn: str, name: str, dim: Any = 1) -> int:
        """LBOUND(name[, dim]) / UBOUND(name[, dim])."""
        if name not in self.arrays:
            raise ValueError(f"SUBSCRIPT OUT OF RANGE: array {name} is not dimensioned")
        k = round_half_even(dim) - 1
        lows, sizes = self._array_shape(self.arrays[name])
        if not 0 <= k < len(sizes):
            raise ValueError(f"SUBSCRIPT OUT OF RANGE: {name} has {len(sizes)} dimension(s)")
        return lows[k] if fn == 'LBOUND' else lows[k] + sizes[k] - 1

    # ── Lvalues (SWAP, INPUT, READ, MID$, by-reference arguments) ──────

    def _lvalue(self, text: str, run_vars: Any) -> LValue:
        """The assignable reference `text` names, its subscripts evaluated."""
        m = _RE_LVALUE.match(text)
        if not m:
            raise ValueError(f"SYNTAX ERROR: '{text.strip()}' is not a variable")
        name, subs, field = m.group(1), m.group(2), m.group(3)
        if subs is None:
            return LValue(name)
        values = [self._safe_eval(s, extra_ns=run_vars) for s in self._split_arg_list(subs)]
        path = re.sub(r'\s+', '', field or '').lstrip('.') or None
        return LValue(name, values, path)

    def _lvalue_kind(self, lv: LValue) -> str:
        """The type a value assigned through `lv` takes."""
        if lv.field:
            elem_type = self._array_kind(lv.name)
            if elem_type not in self.symbols.types:
                raise ValueError(f"TYPE MISMATCH: {lv.name}() elements are not records")
            return self._path_kind(elem_type, lv.field)
        if lv.subs is not None:
            return self._array_kind(lv.name)
        return self._kind(lv.name)

    def _read_lvalue(self, lv: LValue, run_vars: Any = None) -> Any:
        if lv.subs is None:
            field = self._record_of(lv.name, run_vars)
            if field is not None:
                return self._record_get(*field)
            if run_vars is not None and lv.name in run_vars:
                return run_vars[lv.name]
            return self.variables.get(lv.name, self._default_value(lv.name))
        if lv.name not in self.arrays:
            return self._default_value(lv.name, self._array_kind(lv.name))
        elem = self._array_read(lv.name, lv.subs)
        return self._record_get(elem, lv.field) if lv.field else elem

    def _write_lvalue(self, lv: LValue, value: Any, run_vars: Any = None) -> None:
        if lv.subs is None:
            self._store_var(lv.name, value, run_vars)
        else:
            self._array_write(lv.name, lv.subs, value, lv.field)


# ---------------------------------------------------------------------------
# QUBASIC expression evaluation: names, functions and conditions.
# ---------------------------------------------------------------------------

def _basic_round(x: Any, ndigits: Any = None) -> float:
    """Round half away from zero (BASIC convention), not Python's half-to-even.

    round(2.5) == 3, round(-2.5) == -3, round(2.345, 2) == 2.35.
    """
    nd = int(ndigits) if ndigits is not None else 0
    f = 10 ** nd
    y = float(x) * f
    r = math.floor(y + 0.5) if y >= 0 else math.ceil(y - 0.5)
    return (r / f) if nd else float(r)


def _sgn(x: Any) -> int:
    return (x > 0) - (x < 0)


def _cint(x: Any) -> int:
    """CINT: nearest integer, ties to even, within -32768..32767."""
    v = round_half_even(x)
    if not -32768 <= v <= 32767:
        raise ValueError("OVERFLOW")
    return v


def _clng(x: Any) -> int:
    """CLNG: nearest integer, ties to even, within the 32-bit range."""
    v = round_half_even(x)
    if not -2147483648 <= v <= 2147483647:
        raise ValueError("OVERFLOW")
    return v


class _Names:
    """Identifier resolution for one evaluation: the caller's run variables,
    then program variables, constants, arrays and functions."""

    __slots__ = ('t', 'extra', 'variables')

    def __init__(self, terminal: Any, extra: Any) -> None:
        self.t = terminal
        self.variables = terminal.variables
        if isinstance(extra, Scope):
            extra = extra.table
        if extra is self.variables:
            extra = None
        elif extra is not None and not isinstance(extra, NameTable):
            extra = NameTable(extra, terminal.symbols.fold)
        self.extra = extra

    def name(self, name: str) -> Any:
        if self.t._classical_bits:
            self._read_bit(name, name)
        if self.extra is not None and name in self.extra:
            return self.extra[name]
        try:
            return self.variables[name]
        except KeyError:
            return self._unassigned(name)

    def _read_bit(self, key: str, name: str) -> None:
        """A mid-circuit measurement bit read as a number: a circuit has no
        one value for it, so the run goes live."""
        if key in self.t._classical_bits:
            from qubasic_core.engine import MidCircuitRead
            self.t._live_needed = True
            raise MidCircuitRead(f"'{name}' HAS A VALUE IN EACH SHOT: it was measured inside the circuit, "
                                 "so only the program can read it")

    def _unassigned(self, name: str) -> Any:
        """The value of a name that is no variable: a record's field, a
        constant, a function without arguments, a whole array, and otherwise 0
        (or "") where the program runs and an error where operands are strict."""
        t = self.t
        if '.' in name:
            base, path = name.split('.', 1)
            rec = self.extra.get(base) if self.extra is not None else None
            rec = self.variables.get(base) if rec is None else rec
            if isinstance(rec, dict):
                return t._record_get(rec, path)
        up = name.upper()
        if up in _CONSTANTS and up not in t.symbols.hidden:
            return _CONSTANTS[up]
        if up in _ZERO_ARG:
            return getattr(t, _ZERO_ARG[up])()
        if up in t.symbols.fns:
            return t._call_def_fn(up, ())
        function = t._function_key(up)
        if function is not None and not t._running_function(function):
            return t._invoke_function(function, [], t._function_lines())
        if name in t.arrays:
            return t.arrays[name]
        if not t._strict_names:
            return '' if is_string_kind(t._kind(name)) else 0
        raise ValueError(f"UNDEFINED: {name}")

    def call(self, name: str, args: list, nodes: tuple = ()) -> Any:
        t = self.t
        if name in t.arrays:
            if t._classical_bits:
                self._read_bit(f'{name}(', name)
            return t._array_read(name, args)
        up = name.upper()
        key = up if up.startswith('FN') else 'FN' + up
        if key in t.symbols.fns:
            return t._call_def_fn(key, tuple(args))
        function = t._function_key(up)
        if function is not None:
            return t._invoke_function(function, list(args), t._function_lines(), self._references(nodes))
        fn = t._builtin(up)
        if fn is None:
            if not t._strict_names:
                # An array used before DIM reads as zero.
                t._assert_own_array(name)
                t._assert_an_array(name)
                return '' if is_string_kind(t._kind(name)) else 0
            raise ValueError(f"NOT A FUNCTION: {name}")
        return _apply(name, fn, args)

    def _references(self, nodes: tuple) -> list[LValue | None]:
        """What each argument of a FUNCTION names, for passing it by
        reference: a variable or an array element, or None for a value."""
        t = self.t
        refs: list[LValue | None] = []
        for node in nodes:
            ref = None
            if node[0] == 'name' and node[1] not in t.symbols.consts and node[1] in self.variables:
                ref = LValue(node[1])
            elif (node[0] == 'call' and node[2] and node[1] in t.arrays
                  and not any(_calls(sub) for sub in node[2])):
                ref = LValue(node[1], [evaluate(sub, self) for sub in node[2]])
            refs.append(ref)
        return refs

    def index(self, name: str, args: list) -> Any:
        if name in self.t.arrays and len(args) == 1:
            return self.t.arrays[name][int(args[0])]
        raise ValueError(f"UNSUPPORTED SUBSCRIPT: {name}[...]")

    def bound(self, fn: str, name: str, args: list) -> int:
        return self.t._array_bound(fn, name, args[0] if args else 1)

    def address(self, fn: str, name: str, subs: list) -> int:
        """VARSEG and VARPTR of an array element: a segment of the emulated
        memory that is this array's, and the element's place in it."""
        t = self.t
        if name not in t.arrays:
            raise ValueError(f"ILLEGAL FUNCTION CALL: {fn}: {name} is not an array")
        return t._array_segment(name) if fn == 'VARSEG' else t._memory_index(name, subs)[1] & 0xFFFF

    def pointer(self, name: str, subs: list | None) -> str:
        """VARPTR$ of a variable or element: a type byte and two that name it
        to DRAW and PLAY (X runs the string there, = reads the number)."""
        t = self.t
        lv = LValue(name, subs)
        key = (name, *(subs or ()))
        held = t._pointers.setdefault(key, (len(t._pointers), lv))
        code = _POINTER_KIND.get(re.sub(r'\*.*', '', t._lvalue_kind(lv)))
        if code is None:
            raise ValueError(f"TYPE MISMATCH: VARPTR$({name})")
        return code + CP437[held[0] & 0xFF] + CP437[held[0] >> 8 & 0xFF]

    def length(self, node: tuple) -> int | None:
        """LEN of a variable, element or field whose type has a fixed size:
        the bytes a file stores it in (INTEGER 2, LONG 4, SINGLE 4, DOUBLE 8,
        STRING * n n, a record the sum of its fields). None for a
        variable-length string, which LEN measures by its value."""
        t = self.t
        if node[0] == 'name':
            if node[1] in t.arrays:
                return None
            kind = t._kind(node[1])
        elif node[0] == 'call' and node[1] in t.arrays:
            kind = t._array_kind(node[1])
        elif node[0] == 'field' and node[1][0] == 'call' and t._array_kind(node[1][1]) in t.symbols.types:
            kind = t._path_kind(t._array_kind(node[1][1]), node[2])
        else:
            return None
        value = evaluate(node, self)
        if isinstance(value, Record):
            kind = value.type_name
        if kind == 'STRING' or (isinstance(value, str) and not fixed_length(kind)):
            return None
        return t._kind_size(kind, value)

    def array_ref(self, name: str) -> Any:
        """`name()` as an argument: the whole array, when there is one."""
        if name in self.t.arrays:
            return ArrayRef(name)
        return None


# Statements that can put values into the arrays they name.
_FILLS_ARRAYS = frozenset("""
    DIM REDIM COMMON SHARED STATIC READ INPUT LINE SWAP GET PUT FIELD LSET RSET MID$ BLOAD CALL SUB FUNCTION DECLARE
    MEAS SYNDROME SEND SAVE_EXPECT SAVE_PROBS SAVE_AMPS ERASE
""".split())

# Names that read as a value with no argument list (and also accept "()").
_ZERO_ARG = {
    'TIMER': '_run_timer', 'RND': '_rnd', 'DATE$': '_date_str', 'TIME$': '_time_str',
    'INKEY$': '_inkey', 'FREEFILE': '_freefile', 'CSRLIN': '_csrlin', 'ERDEV': '_erdev',
    'ERDEV$': '_erdev_str',
}


def _calls(node: Any) -> bool:
    """Whether an expression calls anything, which evaluating it twice would repeat."""
    return isinstance(node, tuple) and (node[:1] in (('call',), ('index',)) or any(map(_calls, node)))


def _apply(name: str, fn: Any, args: list) -> Any:
    """Call a built-in function; a DOUBLE argument makes a floating-point
    result DOUBLE, as SQR(2#) is."""
    try:
        value = fn(*args)
    except ValueError as e:
        raise ValueError(f"{name}: {explain(e)}") from None
    except ZeroDivisionError:
        raise ValueError("DIVISION BY ZERO") from None
    if type(value) is float and any(type(a) is Double for a in args) and name.upper() != 'CSNG':
        return Double(value)
    return value


_CONSTANTS = {
    'PI': math.pi, 'TAU': math.tau, 'E': math.e, 'SQRT2': math.sqrt(2),
    'TRUE': -1, 'FALSE': 0,
}
BUILTIN_CONSTANTS = frozenset(_CONSTANTS)

# Matrix literals take complex arguments to these.
_COMPLEX_FUNCS = {'exp': cmath.exp, 'sqrt': cmath.sqrt, 'log': cmath.log,
                  'sin': cmath.sin, 'cos': cmath.cos, 'tan': cmath.tan}

_BUILTINS: dict[str, Any] = {}


def _builtin_table(safe_funcs: dict[str, Any]) -> dict[str, Any]:
    """Upper-case name -> function: the math functions plus the string and
    mixed functions (built on first use)."""
    if not _BUILTINS:
        _BUILTINS.update({k.upper(): v for k, v in safe_funcs.items()})
        _BUILTINS.update(STRING_FUNCS)
        _BUILTINS.update(MIXED_FUNCS)
    return _BUILTINS


class ExpressionMixin(LanguageHost):
    """Expression evaluation for the terminal (no eval())."""

    # Unassigned names are an error while this is set. A running program
    # clears it, so its unassigned variables read as 0 (or ""), as in BASIC;
    # qubit indices, gate parameters and matrix literals stay strict.
    _strict_names: bool = True

    _SAFE_FUNCS = {
        'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
        'asin': math.asin, 'acos': math.acos, 'atan': math.atan,
        'atan2': math.atan2,
        'sqrt': math.sqrt, 'log': math.log, 'exp': math.exp,
        # INT floors toward negative infinity (INT(-3.2) = -4).
        # FIX truncates toward zero (FIX(-3.2) = -3) for the other convention.
        'abs': abs, 'int': math.floor, 'fix': math.trunc, 'float': float,
        'min': min, 'max': max, 'round': _basic_round, 'len': len,
        'ceil': math.ceil, 'floor': math.floor,
        # The BASIC spellings: SGN, SQR, ATN, and the conversions (CINT rounds).
        'sgn': _sgn, 'sqr': math.sqrt, 'atn': math.atan,
        'cint': _cint, 'clng': _clng, 'csng': float, 'cdbl': Double,
    }
    _SAFE_CONSTS = {
        'PI': math.pi, 'pi': math.pi,
        'TAU': math.tau, 'tau': math.tau,
        'E': math.e, 'e': math.e,
        'SQRT2': math.sqrt(2), 'sqrt2': math.sqrt(2),
        'True': True, 'False': False,
    }

    def _eval_operand(self, expr: str, run_vars: MutableMapping[str, Any] | None = None) -> Any:
        """Evaluate a quantum operand (gate parameter, qubit index) with
        unassigned names rejected."""
        prev, self._strict_names = self._strict_names, True
        try:
            if run_vars is None:
                return self.eval_expr(expr)
            return self._eval_with_vars(expr, run_vars)
        finally:
            self._strict_names = prev

    # ── Built-in functions ──────────────────────────────────────────────

    def _builtin(self, up: str) -> Any:
        """The built-in function named `up` (upper case), or None."""
        fn = _builtin_table(self._SAFE_FUNCS).get(up)
        if fn is not None:
            return fn
        if up == 'PEEK':
            return self._peek
        if up == 'USR':
            return self._usr_fn
        if up == 'EOF':
            return self._eof
        if up == 'LOF':
            return self._lof
        if up == 'POINT':
            return self._gfx_point
        if up == 'SEEK':
            return self._seek_fn
        if up == 'LOC':
            return self._loc_fn
        if up == 'INPUT$':
            return self._input_chars
        if up == 'PMAP':
            return self._gfx_pmap
        if up == 'SCREEN':
            return self._screen_fn
        if up == 'PLAY':
            return lambda n=0: self._bg_remaining()
        if up == 'ENVIRON$':
            return self._environ_fn
        if up == 'FILEATTR':
            return self._fileattr
        if up == 'LPOS':
            return lambda n=0: self.files.printer_col + 1
        if up == 'INP':
            return self._inp
        if up in _ZERO_ARG:
            method = getattr(self, _ZERO_ARG[up])
            return method if up == 'RND' else (lambda *a: method())
        if up == 'POS':
            return lambda x=0: self.screen.col + 1
        if up == 'FRE':
            try:
                import psutil
                return lambda x=0: psutil.virtual_memory().available
            except ImportError:
                return lambda x=0: 0
        return None

    def _impure_function(self, up: str) -> bool:
        """Whether `up` names a built-in that reads more than its arguments:
        RND, the clock, the keyboard, files, memory or the screen."""
        return up in _ZERO_ARG or up not in _builtin_table(self._SAFE_FUNCS) and self._builtin(up) is not None

    def _function_lines(self) -> Any:
        """The compiled program FUNCTION bodies run from (with the FUNCTION
        table indexed against it)."""
        prog = self._compiled()
        if not self.procs.functions and prog.funcs:
            self._scan_subs(prog)
        return prog

    # ── Evaluation ──────────────────────────────────────────────────────

    def _safe_eval(self, expr: Any, extra_ns: Any = None) -> Any:
        """Evaluate a BASIC expression (see basic_expr for the grammar)."""
        tree = parse(str(expr))
        return evaluate(tree, _Names(self, extra_ns))

    def eval_expr(self, expr: str) -> float:
        """Evaluate a mathematical expression with variables."""
        try:
            return float(self._safe_eval(expr))
        except ValueError:
            raise
        except Exception:
            raise ValueError(f"CANNOT EVALUATE: {expr}")

    def _eval_int(self, expr: Any, run_vars: MutableMapping[str, Any] | None = None) -> int:
        """Evaluate to an integer for memory addresses. Avoids the float
        round-trip of eval_expr, so large hex and bit values keep full integer
        precision."""
        return round_half_even(self._safe_eval(expr, extra_ns=run_vars))

    def _eval_with_vars(self, expr: str, run_vars: Any) -> float | Any:
        """Evaluate expression with runtime variables.

        Returns a float, except that a qiskit ParameterExpression (present
        only during a parametric MINIMIZE/GRADIENT/SWEEP build) passes
        through unfloated so it lands in the circuit as a bindable parameter.
        """
        val = self._safe_eval(expr, extra_ns=run_vars)
        try:
            return float(val)
        except TypeError:
            try:
                from qiskit.circuit import ParameterExpression
            except ImportError:
                raise
            if isinstance(val, ParameterExpression):
                return val
            raise

    def _eval_condition(self, cond: str, run_vars: Any) -> bool:
        """Evaluate a condition: any non-zero number is true."""
        value = self._safe_eval(cond, extra_ns=run_vars)
        if isinstance(value, str):
            raise ValueError("TYPE MISMATCH: a condition needs a number")
        return bool(value)

    # ── Matrix literals ─────────────────────────────────────────────────

    _MATRIX_OPS: dict[type, Any] = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos,
    }

    def _parse_matrix(self, text: str) -> list[Any]:
        """Parse a matrix literal like [[1,0],[0,1j]] (complex entries; the
        constants, math functions and j/im allowed, with exp, sqrt, log and
        the trigonometric functions taking complex values, so exp(j*PI/4)
        works) without eval()."""
        ns = {**self._SAFE_CONSTS, **self._SAFE_FUNCS, **_COMPLEX_FUNCS, 'j': 1j, 'im': 1j}
        for k, v in list(ns.items()):
            ns.setdefault(k.upper(), v)
        try:
            tree = ast.parse(text.strip(), mode='eval')
        except SyntaxError as e:
            raise ValueError(f"MATRIX SYNTAX ERROR in {text.strip()[:60]}: {e.msg}") from None
        return self._ast_eval_matrix(tree.body, ns)

    def _ast_eval_matrix(self, node: ast.AST, ns: dict[str, Any]) -> Any:
        """Evaluate an AST node that should resolve to a nested list of numbers."""
        if isinstance(node, ast.List):
            return [self._ast_eval_matrix(elt, ns) for elt in node.elts]
        return complex(self._ast_eval(node, ns))

    def _ast_eval(self, node: ast.AST, ns: dict[str, Any]) -> Any:
        """One matrix entry: numbers, names from `ns`, + - * / ** and calls."""
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in ns:
                return ns[node.id]
            raise ValueError(f"UNDEFINED: {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._MATRIX_OPS:
            return self._MATRIX_OPS[type(node.op)](self._ast_eval(node.operand, ns))
        if isinstance(node, ast.BinOp) and type(node.op) in self._MATRIX_OPS:
            try:
                return self._MATRIX_OPS[type(node.op)](self._ast_eval(node.left, ns),
                                                       self._ast_eval(node.right, ns))
            except ZeroDivisionError:
                raise ValueError("DIVISION BY ZERO") from None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func = ns.get(node.func.id)
            if callable(func):
                return func(*[self._ast_eval(a, ns) for a in node.args])
            raise ValueError(f"NOT A FUNCTION: {node.func.id}")
        raise ValueError(f"UNSUPPORTED IN A MATRIX: {ast.dump(node)}")

    # ── Names ───────────────────────────────────────────────────────────

    def _assert_assignable(self, name: str) -> None:
        """Reject assignment to a CONST."""
        if name in self.symbols.consts:
            raise ValueError(f"DUPLICATE DEFINITION: '{name}' is a CONST")

    def _run_timer(self) -> float:
        """TIMER: seconds since midnight, local time."""
        now = time.localtime()
        return now.tm_hour * 3600 + now.tm_min * 60 + now.tm_sec + (time.time() % 1.0)

    @staticmethod
    def _date_str() -> str:
        """DATE$: today's date as mm-dd-yyyy."""
        return time.strftime('%m-%d-%Y')

    @staticmethod
    def _time_str() -> str:
        """TIME$: the time of day as hh:mm:ss."""
        return time.strftime('%H:%M:%S')

    def _call_def_fn(self, key: str, args: tuple) -> Any:
        """The value of a one-line DEF FN function: its expression with the
        arguments under its parameters' names, converted to the type its own
        name gives it (FNup$ returns a string)."""
        fn = self.symbols.fns[key]
        params = fn['params']
        if len(args) != len(params):
            raise ValueError(f"ARGUMENT-COUNT MISMATCH: {key} takes {len(params)} argument(s), got {len(args)}")
        given = NameTable(fold=self.symbols.fold)
        for text, value in zip(params, args):
            m = _RE_DECL.match(text)
            if not m:
                raise ValueError(f"SYNTAX ERROR: parameter '{text}' of {key}")
            kind = type_text(m.group(3), m.group(4)) if m.group(3) else None
            given[m.group(1)] = self._coerce(m.group(1), value, kind)
        return self._coerce(key, self._safe_eval(fn['body'], extra_ns=given))
