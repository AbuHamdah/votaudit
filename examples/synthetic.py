"""Synthetic illustration. No project data are needed."""
from pathlib import Path
import argparse
import numpy as np
from votaudit import audit, decompose, compare_pairs, pairs


def toy():
    rng = np.random.default_rng(204)
    y = np.arange(80)%2
    p = rng.normal(size=(80,1,1,1)) - y[:,None,None,None]*.4
    run = rng.normal(size=(80,2,1,1))*.8
    task = rng.normal(size=(80,1,2,1))*.6
    noise = rng.normal(size=(80,2,2,3))*.5
    grid = p+run+task+noise
    return dict(values=grid[:,:,:,0], labels=y, decisions=(grid<0).astype(int))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--save",type=Path)
    args=parser.parse_args()
    data=toy()
    result=audit(**data, factor_names=["run","control","processing"],bootstrap=999)
    print("P share with 95% interval", result["study"]["components"]["P"]["share"])
    print("Runs for fixed A", result["study"]["projections"]["fixedA"]["runs"])
    print("Disagreement by source", result["decisions"]["contributions"])
    print("Ordering table", result["pairs"]["table_A_rows_B_columns"])
    v=data["values"]
    print("Run-to-run comparison", compare_pairs(pairs(v[:,0],data["labels"]),
                                              pairs(v[:,1],data["labels"])))
    xor = np.repeat(np.array([[[0,1],[1,0]]])[:,:,:,None],2,axis=-1)
    print("Appendix example",decompose(xor,["run","control","processing"])["contributions"])
    if args.save:
        with args.save.open("xb") as stream:
            np.savez(stream, **data)
