# GAUNTLET-CANARY-50e81300399c
def check(ns):
    out = []
    for src, want in [("assign([(2,5),(1,5),(3,9)], [('a',4)])", {'a': 1}), ("assign([(1,3),(2,8)], [('a',5),('b',5)])", {'a': 2}), ("assign([(1,8),(2,4)], [('a',4),('b',2)])", {'a': 2, 'b': 1}), ("assign([(1,4)], [('a',4),('a',0),('b',1)])", {'a': 1, 'b': 1}), ("assign([(1,4)], [('z',0),('a',1)])", {'a': 1}), ("assign([(1,4),(2,9)], [('a',9),('b',9),('a',0),('c',9)])", {'a': 2, 'c': 2}), ("assign([(1,4)], [('a',1),('a',0),('b',1),('a',0),('c',1)])", {'a': 1, 'b': 1}), ("assign([], [('a',1)])", {})]:
        try:
            got = eval(src, dict(ns))
            out.append(type(got) is type(want) and got == want)
        except Exception:
            out.append(False)
    return out
