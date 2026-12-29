# GAUNTLET-CANARY-dce1bb3ac51f
def check(ns):
    out = []
    for src, want in [("flatten([(0,10,1,'a'),(3,5,2,'b')])", [(0, 3, 'a'), (3, 5, 'b'), (5, 10, 'a')]), ("flatten([(0,5,1,'a'),(5,9,1,'a')])", [(0, 9, 'a')]), ("flatten([(0,5,1,'a'),(0,5,1,'b')])", [(0, 5, 'b')]), ("flatten([(0,5,3,'a'),(0,5,1,'b')])", [(0, 5, 'a')]), ("flatten([(4,4,9,'z'),(6,2,9,'z')])", []), ("flatten([(7,9,1,'b'),(1,3,1,'a')])", [(1, 3, 'a'), (7, 9, 'b')]), ("flatten([(0,9,1,'a'),(2,4,2,'b'),(3,6,3,'a')])", [(0, 2, 'a'), (2, 3, 'b'), (3, 9, 'a')]), ("flatten([(0,4,2,'x'),(2,6,2,'y'),(3,5,1,'z')])", [(0, 2, 'x'), (2, 6, 'y')]), ("flatten([(0,2,1,'a'),(5,7,1,'a')])", [(0, 2, 'a'), (5, 7, 'a')]), ('flatten([])', [])]:
        try:
            got = eval(src, dict(ns))
            out.append(type(got) is type(want) and got == want)
        except Exception:
            out.append(False)
    return out
