# GAUNTLET-CANARY-cea24f3ca70d
def check(ns):
    out = []
    for src, want in [("(lambda l: (l.hold('a',60), l.available(), l.balance()))(Ledger(100))", (True, 40, 100)), ("(lambda l: (l.hold('a',60), l.hold('b',50), l.available()))(Ledger(100))", (True, False, 40)), ("(lambda l: (l.hold('a',60), l.capture('a',25), l.balance(), l.available()))(Ledger(100))", (True, True, 75, 75)), ("(lambda l: (l.hold('a',60), l.capture('a'), l.capture('a'), l.balance()))(Ledger(100))", (True, True, True, 40)), ("(lambda l: (l.hold('a',60), l.capture('a',25), l.capture('a',30), l.balance()))(Ledger(100))", (True, True, False, 75)), ("(lambda l: (l.hold('a',60), l.void('a'), l.void('a'), l.capture('a'), l.available()))(Ledger(100))", (True, True, True, False, 100)), ("(lambda l: (l.hold('a',10), l.void('a'), l.hold('a',10)))(Ledger(100))", (True, True, False)), ("(lambda l: (l.hold('a',10), l.capture('a',11), l.capture('z'), l.void('z'), l.available()))(Ledger(100))", (True, False, False, False, 90)), ("(lambda l: (l.hold('a',0), l.hold('a',-5), l.hold('a',5)))(Ledger(100))", (False, False, True))]:
        try:
            got = eval(src, dict(ns))
            out.append(type(got) is type(want) and got == want)
        except Exception:
            out.append(False)
    return out
