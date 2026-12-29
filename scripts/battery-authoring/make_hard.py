#!/usr/bin/env python
"""Build `batteries-hard/`: cases hard enough to separate the strongest local models.

The main suite stopped telling top models apart (all 90%+), so these stack several
interacting rules per case. Nothing lands unproven: a reference solution must score
1.0 and a plausible wrong one must score below it, and every puzzle answer is
computed here by brute force rather than typed in.

    python scripts/battery-authoring/make_hard.py
    llm-bench-local run --batteries batteries-hard ...
"""
from __future__ import annotations

import itertools
import sys
import tempfile
import textwrap
from pathlib import Path

from llm_bench_local.scoring.execute import canary_for, code_execution_match

ROOT = Path(__file__).resolve().parents[2]

# (name, spec, [(call, expected)], reference, wrong)
CODE: list[tuple[str, str, list[tuple[str, object]], str, str]] = []


def case(name: str, spec: str, checks: list[tuple[str, object]], ref: str, wrong: str) -> None:
    CODE.append((name, textwrap.dedent(spec).strip(), checks,
                 textwrap.dedent(ref).strip(), textwrap.dedent(wrong).strip()))


case("locker-assign", """
    Write `assign(lockers, parcels)`. `lockers` is a list of (locker_id, size) and `parcels` a list
    of (parcel_id, size), in arrival order. Each parcel takes the smallest free locker whose size is
    at least the parcel's size; ties go to the lowest locker_id. A parcel with size 0 is a pickup:
    its parcel_id names an earlier parcel, whose locker becomes free again. A pickup of an unknown or
    already picked-up parcel is ignored. A parcel that fits nowhere is skipped and never retried.
    Return a dict parcel_id -> locker_id for every parcel that was ever given a locker.
    """,
     [("assign([(2,5),(1,5),(3,9)], [('a',4)])", {"a": 1}),
      ("assign([(1,3),(2,8)], [('a',5),('b',5)])", {"a": 2}),
      ("assign([(1,8),(2,4)], [('a',4),('b',2)])", {"a": 2, "b": 1}),
      ("assign([(1,4)], [('a',4),('a',0),('b',1)])", {"a": 1, "b": 1}),
      ("assign([(1,4)], [('z',0),('a',1)])", {"a": 1}),
      ("assign([(1,4),(2,9)], [('a',9),('b',9),('a',0),('c',9)])", {"a": 2, "c": 2}),
      ("assign([(1,4)], [('a',1),('a',0),('b',1),('a',0),('c',1)])", {"a": 1, "b": 1}),
      ("assign([], [('a',1)])", {})],
     """
     def assign(lockers, parcels):
         free = {i: s for i, s in lockers}
         held, out = {}, {}
         for pid, size in parcels:
             if size == 0:
                 if pid in held:
                     i, s = held.pop(pid)
                     free[i] = s
                 continue
             fit = sorted((s, i) for i, s in free.items() if s >= size)
             if fit:
                 s, i = fit[0]
                 del free[i]
                 held[pid] = (i, s)
                 out[pid] = i
         return out
     """,
     """
     def assign(lockers, parcels):
         free = list(lockers)
         out = {}
         for pid, size in parcels:
             for item in free:
                 if item[1] >= size:
                     out[pid] = item[0]
                     free.remove(item)
                     break
         return out
     """)

case("priority-segments", """
    Write `flatten(spans)`. Each span is (start, end, priority, label) covering the half-open range
    [start, end) of integers. Where spans overlap, the highest priority wins; for equal priority the
    span appearing LATER in the list wins. Spans with end <= start cover nothing. Return the covered
    ranges as a sorted list of (start, end, label), merging neighbours that touch and share a label.
    Gaps are not listed.
    """,
     [("flatten([(0,10,1,'a'),(3,5,2,'b')])", [(0, 3, "a"), (3, 5, "b"), (5, 10, "a")]),
      ("flatten([(0,5,1,'a'),(5,9,1,'a')])", [(0, 9, "a")]),
      ("flatten([(0,5,1,'a'),(0,5,1,'b')])", [(0, 5, "b")]),
      ("flatten([(0,5,3,'a'),(0,5,1,'b')])", [(0, 5, "a")]),
      ("flatten([(4,4,9,'z'),(6,2,9,'z')])", []),
      ("flatten([(7,9,1,'b'),(1,3,1,'a')])", [(1, 3, "a"), (7, 9, "b")]),
      ("flatten([(0,9,1,'a'),(2,4,2,'b'),(3,6,3,'a')])",
       [(0, 2, "a"), (2, 3, "b"), (3, 9, "a")]),
      ("flatten([(0,4,2,'x'),(2,6,2,'y'),(3,5,1,'z')])", [(0, 2, "x"), (2, 6, "y")]),
      ("flatten([(0,2,1,'a'),(5,7,1,'a')])", [(0, 2, "a"), (5, 7, "a")]),
      ("flatten([])", [])],
     """
     def flatten(spans):
         points = sorted({p for s, e, _, _ in spans if e > s for p in (s, e)})
         out = []
         for a, b in zip(points, points[1:]):
             hit = [(p, i, l) for i, (s, e, p, l) in enumerate(spans) if s <= a and e >= b]
             if not hit:
                 continue
             label = max(hit, key=lambda t: (t[0], t[1]))[2]
             if out and out[-1][1] == a and out[-1][2] == label:
                 out[-1] = (out[-1][0], b, label)
             else:
                 out.append((a, b, label))
         return out
     """,
     """
     def flatten(spans):
         cells = {}
         for s, e, p, l in sorted(spans, key=lambda t: t[2]):
             for x in range(s, e):
                 cells[x] = l
         out = []
         for x in sorted(cells):
             if out and out[-1][2] == cells[x]:
                 out[-1] = (out[-1][0], x + 1, cells[x])
             else:
                 out.append((x, x + 1, cells[x]))
         return out
     """)

case("odd-precedence", """
    Write `evaluate(text)` for integer expressions with + - * / and parentheses, using these rules,
    which differ from normal arithmetic: + and - bind TIGHTER than * and /. All binary operators are
    left-associative. Unary minus binds tightest of all and may repeat. / truncates toward zero.
    Spaces may appear anywhere between tokens. Do not use eval or exec. Raise ZeroDivisionError on
    division by zero.
    """,
     [("evaluate('2+3*4')", 20), ("evaluate('2*3+4')", 14), ("evaluate('10-2-3')", 5),
      ("evaluate('-7/2')", -3), ("evaluate('100/5/2')", 10), ("evaluate('--3+1')", 4),
      ("evaluate('2*-3+1')", -4), ("evaluate(' ( 1 + 2 ) * ( 7 - 3 - 1 ) ')", 9),
      ("evaluate('8/3+1*5')", 10), ("evaluate('7')", 7)],
     """
     import re
     def evaluate(text):
         toks = re.findall(r'\\d+|[-+*/()]', text)
         pos = 0
         def peek():
             return toks[pos] if pos < len(toks) else None
         def take():
             nonlocal pos
             pos += 1
             return toks[pos - 1]
         def atom():
             t = take()
             if t == '-':
                 return -atom()
             if t == '(':
                 v = low()
                 take()
                 return v
             return int(t)
         def high():
             v = atom()
             while peek() in ('+', '-'):
                 v = v + atom() if take() == '+' else v - atom()
             return v
         def low():
             v = high()
             while peek() in ('*', '/'):
                 op = take()
                 r = high()
                 if op == '*':
                     v *= r
                 else:
                     q = abs(v) // abs(r)
                     v = q if (v >= 0) == (r > 0) else -q
             return v
         return low()
     """,
     """
     def evaluate(text):
         return int(eval(text))
     """)

case("hold-ledger", """
    Write class `Ledger`. `Ledger(balance)` starts with that many cents. `hold(key, amount)` reserves
    funds: succeeds only if amount > 0, the key was never used before, and amount <= available().
    `capture(key, amount=None)` takes money from an open hold: None means all of it; a smaller amount
    takes that much and releases the rest; more than the hold fails. `void(key)` releases an open
    hold. Each of these three returns True on success and False otherwise, changing nothing on
    failure. Repeating a capture or void that already succeeded with the same arguments returns True
    again without changing anything. `available()` is balance minus open holds; `balance()` is money
    not yet captured.
    """,
     [("(lambda l: (l.hold('a',60), l.available(), l.balance()))(Ledger(100))", (True, 40, 100)),
      ("(lambda l: (l.hold('a',60), l.hold('b',50), l.available()))(Ledger(100))",
       (True, False, 40)),
      ("(lambda l: (l.hold('a',60), l.capture('a',25), l.balance(), l.available()))(Ledger(100))",
       (True, True, 75, 75)),
      ("(lambda l: (l.hold('a',60), l.capture('a'), l.capture('a'), l.balance()))(Ledger(100))",
       (True, True, True, 40)),
      ("(lambda l: (l.hold('a',60), l.capture('a',25), l.capture('a',30), l.balance()))(Ledger(100))",
       (True, True, False, 75)),
      ("(lambda l: (l.hold('a',60), l.void('a'), l.void('a'), l.capture('a'), l.available()))(Ledger(100))",
       (True, True, True, False, 100)),
      ("(lambda l: (l.hold('a',10), l.void('a'), l.hold('a',10)))(Ledger(100))", (True, True, False)),
      ("(lambda l: (l.hold('a',10), l.capture('a',11), l.capture('z'), l.void('z'), l.available()))(Ledger(100))",
       (True, False, False, False, 90)),
      ("(lambda l: (l.hold('a',0), l.hold('a',-5), l.hold('a',5)))(Ledger(100))",
       (False, False, True))],
     """
     class Ledger:
         def __init__(self, balance):
             self._b = balance
             self._open = {}
             self._done = {}
         def hold(self, key, amount):
             if amount <= 0 or key in self._open or key in self._done or amount > self.available():
                 return False
             self._open[key] = amount
             return True
         def capture(self, key, amount=None):
             if key in self._done:
                 kind, taken, held = self._done[key]
                 return kind == 'capture' and taken == (held if amount is None else amount)
             if key not in self._open:
                 return False
             held = self._open[key]
             take = held if amount is None else amount
             if take > held or take < 0:
                 return False
             del self._open[key]
             self._b -= take
             self._done[key] = ('capture', take, held)
             return True
         def void(self, key):
             if key in self._done:
                 return self._done[key][0] == 'void'
             if key not in self._open:
                 return False
             held = self._open.pop(key)
             self._done[key] = ('void', 0, held)
             return True
         def available(self):
             return self._b - sum(self._open.values())
         def balance(self):
             return self._b
     """,
     """
     class Ledger:
         def __init__(self, balance):
             self._b = balance
             self._open = {}
         def hold(self, key, amount):
             if amount > self.available():
                 return False
             self._open[key] = amount
             return True
         def capture(self, key, amount=None):
             if key not in self._open:
                 return False
             held = self._open.pop(key)
             self._b -= held if amount is None else amount
             return True
         def void(self, key):
             return self._open.pop(key, None) is not None
         def available(self):
             return self._b - sum(self._open.values())
         def balance(self):
             return self._b
     """)

case("caret-ranges", """
    Write `best(versions, constraint)`. Versions are strings 'MAJOR.MINOR.PATCH'. A constraint is one
    or more space-separated terms that must ALL hold. Terms: '=X', 'X' (same as '='), '>=X', '<X',
    '~X' (>= X and same major and minor), '^X' (>= X and the left-most non-zero part of X unchanged:
    ^1.2.3 keeps major 1; ^0.2.3 keeps 0.2; ^0.0.3 allows only 0.0.3). Versions compare numerically.
    Return the highest version that satisfies the constraint, or None.
    """,
     [("best(['1.2.3','1.10.0','2.0.0'], '^1.2.3')", "1.10.0"),
      ("best(['0.2.3','0.2.9','0.3.0'], '^0.2.3')", "0.2.9"),
      ("best(['0.0.3','0.0.4'], '^0.0.3')", "0.0.3"),
      ("best(['1.2.9','1.3.0'], '~1.2.3')", "1.2.9"),
      ("best(['1.9.0','1.10.0'], '>=1.0.0 <1.10.0')", "1.9.0"),
      ("best(['1.0.0','2.0.0'], '1.0.0')", "1.0.0"),
      ("best(['1.0.0'], '^2.0.0')", None),
      ("best(['1.4.0','1.5.0','1.6.0'], '^1.4.0 <1.6.0')", "1.5.0"),
      ("best(['1.2.2','1.2.3'], '=1.2.3')", "1.2.3"),
      ("best([], '>=0.0.0')", None)],
     """
     def best(versions, constraint):
         def p(v):
             return tuple(int(x) for x in v.split('.'))
         def ok(v, term):
             for op in ('>=', '<', '=', '~', '^'):
                 if term.startswith(op):
                     x = p(term[len(op):])
                     break
             else:
                 op, x = '=', p(term)
             if op == '>=':
                 return v >= x
             if op == '<':
                 return v < x
             if op == '=':
                 return v == x
             if op == '~':
                 return v >= x and v[:2] == x[:2]
             n = 1 if x[0] else 2 if x[1] else 3
             return v >= x and v[:n] == x[:n]
         good = [v for v in versions if all(ok(p(v), t) for t in constraint.split())]
         return max(good, key=p) if good else None
     """,
     """
     def best(versions, constraint):
         def p(v):
             return tuple(int(x) for x in v.split('.'))
         term = constraint.split()[0]
         x = p(term.lstrip('^~>=<'))
         good = [v for v in versions if p(v) >= x and p(v)[0] == x[0]]
         return max(good) if good else None
     """)

case("build-order", """
    Write `order(deps)`. `deps` maps a task name to the list of task names it needs. A name that only
    appears inside a list is a task with no needs. Return a list in which every task follows all its
    needs; whenever several tasks are ready, take the alphabetically smallest first. If there is a
    cycle, instead return ('cycle', names) where names is the sorted list of exactly those tasks that
    lie on some cycle (not the tasks that merely depend on one). A task needing itself is a cycle.
    """,
     [("order({'b':['a'],'c':['a']})", ["a", "b", "c"]),
      ("order({'a':['c'],'b':[]})", ["b", "c", "a"]),
      ("order({'x':['y'],'y':['x']})", ("cycle", ["x", "y"])),
      ("order({'x':['y'],'y':['x'],'z':['x']})", ("cycle", ["x", "y"])),
      ("order({'a':['a'],'b':['a']})", ("cycle", ["a"])),
      ("order({'a':['b'],'b':['c'],'c':['a'],'d':['e'],'e':['d'],'f':['a','d']})",
       ("cycle", ["a", "b", "c", "d", "e"])),
      ("order({'p':['q'],'q':['r'],'r':['q'],'s':['p']})", ("cycle", ["q", "r"])),
      ("order({})", []),
      ("order({'m':['b','z'],'b':[],'a':['m']})", ["b", "z", "m", "a"])],
     """
     def order(deps):
         graph = {k: set(v) for k, v in deps.items()}
         for v in list(graph.values()):
             for n in v:
                 graph.setdefault(n, set())
         def reaches(a, b):
             seen, stack = set(), list(graph[a])
             while stack:
                 n = stack.pop()
                 if n == b:
                     return True
                 if n not in seen:
                     seen.add(n)
                     stack.extend(graph[n])
             return False
         loop = sorted(n for n in graph if reaches(n, n))
         if loop:
             return ('cycle', loop)
         done, out = set(), []
         while len(out) < len(graph):
             n = min(k for k in graph if k not in done and graph[k] <= done)
             done.add(n)
             out.append(n)
         return out
     """,
     """
     def order(deps):
         graph = {k: set(v) for k, v in deps.items()}
         for v in list(graph.values()):
             for n in v:
                 graph.setdefault(n, set())
         done, out = set(), []
         while len(out) < len(graph):
             ready = sorted(k for k in graph if k not in done and graph[k] <= done)
             if not ready:
                 return ('cycle', sorted(set(graph) - done))
             for n in ready:
                 done.add(n)
                 out.append(n)
         return out
     """)

case("template-render", """
    Write `render(template, ctx)`. `{{name}}` is replaced by str(ctx[name]); `{{a.b}}` looks up nested
    dicts; spaces inside the braces are ignored. A missing name renders as an empty string.
    `{{#name}}...{{/name}}` is a section: rendered once per item if the value is a list (the item,
    when a dict, adds its keys on top of the outer context; otherwise it is available as `{{.}}`),
    once if the value is otherwise truthy, not at all if falsy or missing. `{{^name}}...{{/name}}` is
    rendered only when the value is falsy or missing. Sections nest, including same names.
    A backslash before `{{` produces a literal `{{` and removes the backslash.
    """,
     [("render('Hi {{name}}!', {'name':'Bo'})", "Hi Bo!"),
      ("render('[{{ a.b }}][{{a.c}}]', {'a':{'b':1}})", "[1][]"),
      ("render('{{#xs}}<{{.}}>{{/xs}}', {'xs':[1,2]})", "<1><2>"),
      ("render('{{#xs}}{{n}}-{{t}};{{/xs}}', {'t':'z','xs':[{'n':1},{'n':2,'t':'q'}]})",
       "1-z;2-q;"),
      ("render('{{^xs}}none{{/xs}}{{#xs}}some{{/xs}}', {'xs':[]})", "none"),
      ("render('{{#a}}{{#a}}x{{/a}}{{/a}}', {'a':True})", "x"),
      ("render('{{#a}}{{#b}}{{.}}{{/b}}|{{/a}}', {'a':[{'b':[1,2]},{'b':[]}]})", "12||"),
      (r"render(r'\{{x}} {{x}}', {'x':5})", "{{x}} 5"),
      ("render('{{#on}}{{v}}{{/on}}', {'on':1,'v':'ok'})", "ok")],
     """
     import re
     def render(template, ctx):
         toks = re.split(r'(\\\\\\{\\{|\\{\\{.*?\\}\\})', template)
         def parse(i, closing):
             nodes = []
             while i < len(toks):
                 t = toks[i]
                 i += 1
                 if t == '\\\\{{':
                     nodes.append(('text', '{{'))
                 elif t.startswith('{{') and t.endswith('}}'):
                     body = t[2:-2].strip()
                     if body[:1] in ('#', '^'):
                         name = body[1:].strip()
                         kids, i = parse(i, name)
                         nodes.append((body[0], name, kids))
                     elif body[:1] == '/' and body[1:].strip() == closing:
                         return nodes, i
                     else:
                         nodes.append(('var', body))
                 else:
                     nodes.append(('text', t))
             return nodes, i
         def look(scope, name):
             if name == '.':
                 return scope.get('.')
             v = scope
             for part in name.split('.'):
                 if not isinstance(v, dict) or part not in v:
                     return None
                 v = v[part]
             return v
         def run(nodes, scope):
             out = []
             for n in nodes:
                 if n[0] == 'text':
                     out.append(n[1])
                 elif n[0] == 'var':
                     v = look(scope, n[1])
                     out.append('' if v is None else str(v))
                 else:
                     v = look(scope, n[1])
                     if n[0] == '^':
                         if not v:
                             out.append(run(n[2], scope))
                     elif isinstance(v, list):
                         for item in v:
                             extra = item if isinstance(item, dict) else {}
                             out.append(run(n[2], {**scope, **extra, '.': item}))
                     elif v:
                         out.append(run(n[2], scope))
             return ''.join(out)
         return run(parse(0, None)[0], ctx)
     """,
     """
     import re
     def render(template, ctx):
         return re.sub(r'\\{\\{\\s*(\\w+)\\s*\\}\\}', lambda m: str(ctx.get(m.group(1), '')), template)
     """)

case("pinned-ttl-cache", """
    Write class `Cache(capacity)`. `put(key, value, now, ttl=None, pinned=False)` stores an entry that
    expires at now+ttl (it is gone when now >= that time; None means never). Replacing a key replaces
    all of its settings. `get(key, now)` returns the value or None, and a successful get makes the key
    most recently used; so does put. When a put of a NEW key would exceed capacity, first drop every
    expired entry; if still full, drop the least recently used UNPINNED entry; if every entry is
    pinned, the put does nothing and returns False. Otherwise put returns True.
    `size(now)` is the number of unexpired entries.
    """,
     [("(lambda c: (c.put('a',1,0), c.put('b',2,0), c.get('a',1), c.put('c',3,1), c.get('b',2), c.get('a',2)))(Cache(2))",
       (True, True, 1, True, None, 1)),
      ("(lambda c: (c.put('a',1,0,ttl=5), c.get('a',4), c.get('a',5), c.size(5)))(Cache(2))",
       (True, 1, None, 0)),
      ("(lambda c: (c.put('a',1,0,pinned=True), c.put('b',2,0), c.put('c',3,0), c.get('a',0), c.get('b',0)))(Cache(2))",
       (True, True, True, 1, None)),
      ("(lambda c: (c.put('a',1,0,pinned=True), c.put('b',2,0), c.get('b',0)))(Cache(1))",
       (True, False, None)),
      ("(lambda c: (c.put('a',1,0), c.put('b',2,0,ttl=1), c.put('c',3,5), c.get('a',5), c.get('c',5)))(Cache(2))",
       (True, True, True, 1, 3)),
      ("(lambda c: (c.put('a',1,0,pinned=True,ttl=2), c.put('b',2,3), c.get('b',3), c.size(3)))(Cache(1))",
       (True, True, 2, 1)),
      ("(lambda c: (c.put('a',1,0,pinned=True), c.put('a',2,0), c.put('b',3,0), c.get('a',0), c.get('b',0)))(Cache(1))",
       (True, True, True, None, 3))],
     """
     class Cache:
         def __init__(self, capacity):
             self.cap = capacity
             self.d = {}
         def _live(self, key, now):
             e = self.d.get(key)
             return e is not None and (e[1] is None or now < e[1])
         def put(self, key, value, now, ttl=None, pinned=False):
             if key not in self.d and len(self.d) >= self.cap:
                 for k in [k for k in self.d if not self._live(k, now)]:
                     del self.d[k]
                 if len(self.d) >= self.cap:
                     for k in self.d:
                         if not self.d[k][2]:
                             del self.d[k]
                             break
                     else:
                         return False
             self.d.pop(key, None)
             self.d[key] = (value, None if ttl is None else now + ttl, pinned)
             return True
         def get(self, key, now):
             if not self._live(key, now):
                 return None
             e = self.d.pop(key)
             self.d[key] = e
             return e[0]
         def size(self, now):
             return sum(self._live(k, now) for k in self.d)
     """,
     """
     class Cache:
         def __init__(self, capacity):
             self.cap = capacity
             self.d = {}
         def put(self, key, value, now, ttl=None, pinned=False):
             if key not in self.d and len(self.d) >= self.cap:
                 del self.d[next(iter(self.d))]
             self.d[key] = value
             return True
         def get(self, key, now):
             return self.d.get(key)
         def size(self, now):
             return len(self.d)
     """)


def puzzles() -> list[tuple[str, str, str]]:
    """(name, question, answer) with each answer found by exhaustive search."""
    out = []
    n = sum(1 for p in itertools.permutations(range(7))
            if abs(p.index(0) - p.index(1)) > 1 and p.index(2) < p.index(3)
            and p.index(4) not in (0, 6))
    out.append(("seating", "Seven people A, B, C, D, E, F, G stand in a single row. A and B are not "
                "next to each other. C is somewhere left of D. E is at neither end. How many "
                "different rows are possible?", str(n)))
    jugs = sum(1 for k in range(1, 2001)
               if k % 7 == 3 and k % 11 == 5 and sum(map(int, str(k))) % 2 == 0)
    out.append(("remainders", "How many integers from 1 to 2000 leave remainder 3 when divided by 7, "
                "remainder 5 when divided by 11, and have an even digit sum?", str(jugs)))
    coins = [(a, b, c, d) for a in range(41) for b in range(21) for c in range(9) for d in range(5)
             if 5 * a + 10 * b + 25 * c + 50 * d == 200 and (a + b + c + d) % 3 == 0]
    out.append(("coins", "Using 5, 10, 25 and 50 cent coins (any number of each, including none), in "
                "how many ways can you make exactly 200 cents using a total number of coins that "
                "is divisible by 3? Order does not matter.", str(len(coins))))
    best = 0
    jobs = [(1, 4, 5), (3, 5, 1), (0, 6, 8), (5, 7, 4), (3, 9, 6), (5, 9, 2), (6, 10, 4),
            (8, 11, 3), (8, 12, 5), (2, 14, 13)]
    for r in range(len(jobs) + 1):
        for chosen in itertools.combinations(jobs, r):
            if all(a[1] <= b[0] or b[1] <= a[0] for a, b in itertools.combinations(chosen, 2)):
                best = max(best, sum(c[2] for c in chosen))
    listing = "; ".join(f"from {s} to {e} pays {p}" for s, e, p in jobs)
    out.append(("bookings", "One room, these booking requests (hours): " + listing + ". Bookings "
                "that only touch at an endpoint do not overlap. What is the largest total payment "
                "from bookings that do not overlap?", str(best)))
    paths = 0

    def walk(x: int, y: int, last: str, run: int) -> None:
        nonlocal paths
        if (x, y) == (6, 5):
            paths += 1
            return
        for dx, dy, m in ((1, 0, "R"), (0, 1, "U")):
            nx, ny = x + dx, y + dy
            nr = run + 1 if m == last else 1
            if nx <= 6 and ny <= 5 and nr <= 2 and (nx, ny) != (3, 2):
                walk(nx, ny, m, nr)

    walk(0, 0, "", 0)
    out.append(("grid-paths", "On a grid, walk from (0,0) to (6,5) moving only right or up one step "
                "at a time. You may never make three steps in a row in the same direction, and may "
                "not pass through the point (3,2). How many such walks are there?", str(paths)))
    state, seen = 27, 0
    while state != 1:
        state = state // 2 if state % 2 == 0 else 3 * state + 1
        seen += state > 100
    out.append(("trace", "Start with 27. Repeatedly: if the number is even halve it, otherwise "
                "triple it and add 1. Stop at 1. How many of the numbers produced after the start "
                "are greater than 100?", str(seen)))
    return out


def final_answer(answer: str) -> str:
    """The number, as the last thing said. These measure reasoning, so a model
    that shows its working and then lands on the right number has solved it."""
    return rf"(?<![\d.,]){answer}(?![\d])[\s*.`$}}\])]*$"


def check_source(case_id: str, checks: list[tuple[str, object]]) -> str:
    lines = [f"# {canary_for(case_id)}", "def check(ns):", "    out = []",
             f"    for src, want in {checks!r}:", "        try:",
             "            got = eval(src, dict(ns))",
             "            out.append(type(got) is type(want) and got == want)",
             "        except Exception:", "            out.append(False)", "    return out", ""]
    return "\n".join(lines)


def main() -> int:
    cases_dir = ROOT / "cases" / "hard"
    battery_dir = ROOT / "batteries-hard"
    (cases_dir / "tests").mkdir(parents=True, exist_ok=True)
    battery_dir.mkdir(exist_ok=True)
    code_yaml = ["capability: code-hard", "context_floor: 0", "max_tokens: 8192", "cases:"]
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, spec, checks, ref, wrong in CODE:
            tests = check_source(name, checks)
            path = Path(tmp) / f"{name}.py"
            path.write_text(tests, encoding="utf-8")
            good = code_execution_match(ref, path, timeout_s=15.0)
            poor = code_execution_match(wrong, path, timeout_s=15.0)
            if good.score != 1.0 or poor.score is None or poor.score >= 1.0:
                bad.append(f"{name}: reference {good.score} ({good.detail[:200]}), "
                           f"wrong {poor.score} ({poor.failure_mode})")
                continue
            (cases_dir / f"{name}.txt").write_text(
                spec + "\n\nOutput only Python code.\n", encoding="utf-8")
            (cases_dir / "tests" / f"{name}.py").write_text(tests, encoding="utf-8")
            code_yaml += [f"  - id: {name}", f"    prompt_file: cases/hard/{name}.txt",
                          "    scoring: code-exec", f"    tests_file: cases/hard/tests/{name}.py",
                          "    timeout_s: 10", "    tier: T4"]
    puzzle_yaml = ["capability: reasoning-hard", "context_floor: 0", "max_tokens: 8192", "cases:"]
    for name, question, answer in puzzles():
        (cases_dir / f"{name}.txt").write_text(
            question + "\n\nReply with the number only.\n", encoding="utf-8")
        puzzle_yaml += [f"  - id: {name}", f"    prompt_file: cases/hard/{name}.txt",
                        "    scoring: regex", f"    pattern: '{final_answer(answer)}'", "    tier: T4"]
        print(name, answer)
    (battery_dir / "code-hard.yaml").write_text("\n".join(code_yaml) + "\n", encoding="utf-8")
    (battery_dir / "reasoning-hard.yaml").write_text("\n".join(puzzle_yaml) + "\n",
                                                     encoding="utf-8")
    print(f"{len(CODE) - len(bad)} of {len(CODE)} code cases proven")
    for line in bad:
        print("REJECTED", line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
