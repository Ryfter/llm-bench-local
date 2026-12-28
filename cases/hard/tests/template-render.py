# GAUNTLET-CANARY-2322b1b0a843
def check(ns):
    out = []
    for src, want in [("render('Hi {{name}}!', {'name':'Bo'})", 'Hi Bo!'), ("render('[{{ a.b }}][{{a.c}}]', {'a':{'b':1}})", '[1][]'), ("render('{{#xs}}<{{.}}>{{/xs}}', {'xs':[1,2]})", '<1><2>'), ("render('{{#xs}}{{n}}-{{t}};{{/xs}}', {'t':'z','xs':[{'n':1},{'n':2,'t':'q'}]})", '1-z;2-q;'), ("render('{{^xs}}none{{/xs}}{{#xs}}some{{/xs}}', {'xs':[]})", 'none'), ("render('{{#a}}{{#a}}x{{/a}}{{/a}}', {'a':True})", 'x'), ("render('{{#a}}{{#b}}{{.}}{{/b}}|{{/a}}', {'a':[{'b':[1,2]},{'b':[]}]})", '12||'), ("render(r'\\{{x}} {{x}}', {'x':5})", '{{x}} 5'), ("render('{{#on}}{{v}}{{/on}}', {'on':1,'v':'ok'})", 'ok')]:
        try:
            got = eval(src, dict(ns))
            out.append(type(got) is type(want) and got == want)
        except Exception:
            out.append(False)
    return out
