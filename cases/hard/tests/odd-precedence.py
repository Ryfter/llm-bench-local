# GAUNTLET-CANARY-b6a9e8da3f9b
def check(ns):
    out = []
    for src, want in [("evaluate('2+3*4')", 20), ("evaluate('2*3+4')", 14), ("evaluate('10-2-3')", 5), ("evaluate('-7/2')", -3), ("evaluate('100/5/2')", 10), ("evaluate('--3+1')", 4), ("evaluate('2*-3+1')", -4), ("evaluate(' ( 1 + 2 ) * ( 7 - 3 - 1 ) ')", 9), ("evaluate('8/3+1*5')", 10), ("evaluate('7')", 7)]:
        try:
            got = eval(src, dict(ns))
            out.append(type(got) is type(want) and got == want)
        except Exception:
            out.append(False)
    return out
