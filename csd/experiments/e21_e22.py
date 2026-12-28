"""Run from csd with PYTHONPATH=src."""
import json
from pathlib import Path
from csd.balanced import signed_poles
from csd.cyclorank import verify, relations, defects, binary_basis

if __name__ == "__main__":
    result = {"certificate":verify(), "nullities_K_Q":{}, "bases":{}}
    for n in range(2,121,2):
        if 120%n:
            continue
        dims = [len(relations(n,q)) for q in (False,True)]
        if tuple(dims)!=defects(n):
            raise ArithmeticError(n)
        result["nullities_K_Q"][n] = dims
        if dims[1]:
            result["bases"][n] = binary_basis(n)
    poles = [(1,1,1,0)]+[(3,-1,r,0) for r in (1,2,3)]
    result["mixed_relation"] = signed_poles("1/2",poles)[1]
    Path("results/e21_e22.json").write_text(
        json.dumps(result,default=str,indent=2)+"\n",encoding="utf8")
    print(result["certificate"],result["nullities_K_Q"],result["mixed_relation"])
