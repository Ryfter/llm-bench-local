# GAUNTLET-CANARY-92a6c8a54d1c
def check(ns):
    out = []
    for src, want in [("(lambda c: (c.put('a',1,0), c.put('b',2,0), c.get('a',1), c.put('c',3,1), c.get('b',2), c.get('a',2)))(Cache(2))", (True, True, 1, True, None, 1)), ("(lambda c: (c.put('a',1,0,ttl=5), c.get('a',4), c.get('a',5), c.size(5)))(Cache(2))", (True, 1, None, 0)), ("(lambda c: (c.put('a',1,0,pinned=True), c.put('b',2,0), c.put('c',3,0), c.get('a',0), c.get('b',0)))(Cache(2))", (True, True, True, 1, None)), ("(lambda c: (c.put('a',1,0,pinned=True), c.put('b',2,0), c.get('b',0)))(Cache(1))", (True, False, None)), ("(lambda c: (c.put('a',1,0), c.put('b',2,0,ttl=1), c.put('c',3,5), c.get('a',5), c.get('c',5)))(Cache(2))", (True, True, True, 1, 3)), ("(lambda c: (c.put('a',1,0,pinned=True,ttl=2), c.put('b',2,3), c.get('b',3), c.size(3)))(Cache(1))", (True, True, 2, 1)), ("(lambda c: (c.put('a',1,0,pinned=True), c.put('a',2,0), c.put('b',3,0), c.get('a',0), c.get('b',0)))(Cache(1))", (True, True, True, None, 3))]:
        try:
            got = eval(src, dict(ns))
            out.append(type(got) is type(want) and got == want)
        except Exception:
            out.append(False)
    return out
