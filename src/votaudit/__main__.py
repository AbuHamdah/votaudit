"""Command-line report from a local NPZ file."""
from pathlib import Path
import argparse
import json
import math
import numpy as np
from . import audit


def finite(d):
    if isinstance(d, dict):
        return {key:finite(v) for key,v in d.items()}
    if isinstance(d, list):
        return [finite(v) for v in d]
    if isinstance(d,float) and not math.isfinite(d):
        return "infinite" if math.isinf(d) else None
    return d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path,help="NPZ with values, optional labels and decisions")
    p.add_argument("--out",type=Path,help="Write to a new JSON file, otherwise print.")
    p.add_argument("--target",type=float,default=.80)
    p.add_argument("--bootstrap",type=int,default=10000)
    p.add_argument("--seed",type=int,default=172904)
    p.add_argument("--threshold",type=float)
    p.add_argument("--higher",action="store_true",help="Larger values indicate group 1.")
    p.add_argument("--factors",nargs="+",help="Factor names for the decision axes.")
    p.add_argument("--ties",choices=["raise","exclude"],default="raise")
    a=p.parse_args()
    with np.load(a.data,allow_pickle=False) as z:
        keys={k:z[k] for k in ("labels","decisions") if k in z}
        report=audit(z["values"],**keys,lower=not a.higher,threshold=a.threshold,
                     factor_names=a.factors,ties=a.ties,bootstrap=a.bootstrap,
                     seed=a.seed,target=a.target)
    output=json.dumps(finite(report),allow_nan=False,indent=2)
    if a.out is None:
        print(output)
    else:
        with a.out.open("x",encoding="utf-8") as fp:
            fp.write(output+"\n")


if __name__=="__main__":
    main()
