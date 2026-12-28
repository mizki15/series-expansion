"""From csd with PYTHONPATH=src. Compare two independent dimension algorithms."""
import json
from itertools import combinations_with_replacement, product
from pathlib import Path
from csd.periods import classify, ranks, stuffle


def run():
    count = 0
    def check(blocks):
        nonlocal count
        dim,rels = classify(blocks)
        if dim!=sum(ranks(blocks).values()):
            raise ArithmeticError((blocks,dim,ranks(blocks)))
        count += 1
        return dim,rels

    for m,n in combinations_with_replacement(range(3,13),2):
        for s,t in product((2,3),repeat=2):
            check([[(m,s),(n,t)]])
    for m,n in combinations_with_replacement((3,4,5,6,8,10,12),2):
        check([[(m,2),(n,4)],[(m,3),(n,3)],[(m,6)],[(n,6)]])
    for m,n,h in combinations_with_replacement((3,4,6,8,12),3):
        check([[(m,2),(n,3),(h,2)],[(h,4),(m,3)],[(n,7)]])
    example = [[(3,2),(5,2)],[(15,4)]]
    dim,rels = check(example)
    def encode(rel):
        return [[i,a,str(c)] for (i,a),c in sorted(rel.items())]
    large = [(q,2) for q in (6,10,14,22,26,34,38,46,58,62)]
    odd = [q//2 for q,_ in large]
    chain = [(a*b,2) for a,b in zip(odd,odd[1:])]
    return dict(cases=count,blocks=example,rank=dim,relations=list(map(encode,rels)),
                first_product=[[w,c] for w,c in stuffle(example[0],(1,1)).items()],
                base=large,chain=chain,separate=ranks([large+large[:-1]]),
                connected=ranks([large+chain]))


if __name__=="__main__":
    data = run()
    print(data["cases"], data["separate"], data["connected"])
    Path("results/e23_e24.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")

