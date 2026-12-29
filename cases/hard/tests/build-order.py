# GAUNTLET-CANARY-69751a8e19a4
def check(ns):
    out = []
    for src, want in [("order({'b':['a'],'c':['a']})", ['a', 'b', 'c']), ("order({'a':['c'],'b':[]})", ['b', 'c', 'a']), ("order({'x':['y'],'y':['x']})", ('cycle', ['x', 'y'])), ("order({'x':['y'],'y':['x'],'z':['x']})", ('cycle', ['x', 'y'])), ("order({'a':['a'],'b':['a']})", ('cycle', ['a'])), ("order({'a':['b'],'b':['c'],'c':['a'],'d':['e'],'e':['d'],'f':['a','d']})", ('cycle', ['a', 'b', 'c', 'd', 'e'])), ("order({'p':['q'],'q':['r'],'r':['q'],'s':['p']})", ('cycle', ['q', 'r'])), ('order({})', []), ("order({'m':['b','z'],'b':[],'a':['m']})", ['b', 'z', 'm', 'a'])]:
        try:
            got = eval(src, dict(ns))
            out.append(type(got) is type(want) and got == want)
        except Exception:
            out.append(False)
    return out
