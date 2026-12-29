from co19 import tasks
from co19_math import fields,build
from itertools import product
for g in 'BCD':
    attempts=passed=0
    for t in tasks():
        choices=fields(t,g) if g!='B' else {}
        ok=0
        for params in product(*choices.values()):
            attempts+=1
            try:item=build(t,g,dict(zip(choices,params)))
            except ValueError:continue
            assert all(item[x] for x in ('stem','solution','answer','structure'))
            passed+=1
            ok+=1
        assert ok,t
    print(g,attempts,passed)
