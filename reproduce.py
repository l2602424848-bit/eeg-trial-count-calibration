"""Recompute paper statistics from the companion numeric inputs."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE/"data"
REF=HERE/"reference"
OUT=HERE/"results"
N=200
REPS=4000
FIELDS=("estimate","lo95","hi95")

def read_csv(path):
    with path.open(newline="",encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))

def value(text):
    return float(text) if text else float("nan")

def bootstrap_ci(draws):
    finite=draws[np.isfinite(draws)]
    return np.quantile(finite,[.025,.975]).tolist() if finite.size else [float("nan")]*2

def save_table(name,keys,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow([*keys,*FIELDS])
        writer.writerows(rows)
    ref={tuple(r[k] for k in keys):[value(r[col]) for col in FIELDS] for r in read_csv(REF/name)}
    assert len(rows)==len(ref),name
    for row in rows:
        key=tuple(str(x) for x in row[:-3])
        np.testing.assert_allclose(row[-3:],ref[key],atol=1e-9,rtol=0,equal_nan=True,err_msg=f"{name} {key}")

def table1(ref):
    q=read_csv(DATA/"table1_source.csv")
    gap=[float(r["gap_A"]) for r in q]
    assert len(q)==ref["configurations"] and all(int(r["pred_identical"])==1 for r in q)
    np.testing.assert_allclose([min(gap),max(gap)],ref["gap_pp_range"],atol=1e-12,rtol=0)
    return dict(configurations=len(q),gap_pp_range=[min(gap),max(gap)])

def table2(ref):
    with np.load(DATA/"table2_paired_by_concept.npz",allow_pickle=False) as d:
        cell=np.zeros((N,288))
        present=np.zeros((N,288))
        np.put_along_axis(cell,d["concepts"].T,d["delta"].T,axis=0)
        np.put_along_axis(present,d["concepts"].T,np.ones((100,288)),axis=0)
    rng=np.random.default_rng(20261229)
    weights=np.stack([np.bincount(draw,minlength=N) for draw in rng.integers(0,N,(REPS,N))]).astype(float)
    bootstrap=((weights@cell)/(weights@present)).mean(axis=1)
    result=[float(bootstrap.mean()),*bootstrap_ci(bootstrap)]
    np.testing.assert_allclose(result,[ref["delta_brier_permille"],*ref["ci95"]],atol=2e-8,rtol=0)
    return dict(delta_brier_permille=result[0],ci95=result[1:])

def table5(ref):
    rows={}
    with np.load(DATA/"table5_holdout_cost_by_concept.npz",allow_pickle=False) as d:
        for key,values in zip(d["arms"],d["counts"]):
            n,trial,wrong=values.sum(axis=0)
            assert n==48000
            x=dict(mean_trials=float(trial/n),error_pct=float(100*wrong/n))
            np.testing.assert_allclose([x["mean_trials"],x["error_pct"]],
                                        [ref[key]["mean_trials"],ref[key]["error_pct"]],atol=1e-10,rtol=0)
            rows[key]=x
    return rows

def s1():
    result=[]
    w=np.random.default_rng(2026120130).multinomial(N,[1/N]*N,REPS).astype(float)
    with np.load(DATA/"s1_transfer_by_concept.npz",allow_pickle=False) as d:
        metrics=d["metrics"]
        for keys,values,n in zip(d["keys"],d["sums"],d["counts"]):
            draws=(w@values)/(w@n)[:,None]
            for j,metric in enumerate(metrics):
                result.append([*keys,metric,float(values[:,j].sum()/n.sum()),*bootstrap_ci(draws[:,j])])
    save_table("transfer_matrix.csv",("cohort","source_count","query_count","metric"),result)
    return len(result)

def quantities(counts):
    n,trials,wrong,early,v,ok=np.moveaxis(counts,-1,0)
    return np.stack([trials/n,wrong/n,early/n,v/n,
                     np.divide(ok,v,out=np.full_like(v,np.nan,dtype=float),where=v!=0)],axis=-1)

def s2():
    metrics=("mean_trials","stop_error","early_false","voluntary_rate","voluntary_precision")
    levels,paired=[],[]
    weights=np.random.default_rng(2026120131).multinomial(N,[1/N]*N,REPS).astype(float)
    with np.load(DATA/"s2_locked_paths_by_concept.npz",allow_pickle=False) as d:
        cells={tuple(key):x for key,x in zip(d["keys"],d["counts"])}
    for criterion,setting,family in sorted({key[:3] for key in cells}):
        combo=criterion,setting,family
        runs={}
        for score in ("h16","fixed80"):
            x=cells[(*combo,score)]
            est=quantities(x.sum(axis=0))
            intervals=quantities(weights@x)
            for j,metric in enumerate(metrics):
                levels.append([*combo,score,metric,float(est[j]),*bootstrap_ci(intervals[:,j])])
            runs[score]=est,intervals
        d=runs["h16"][0]-runs["fixed80"][0]
        b=runs["h16"][1]-runs["fixed80"][1]
        for j,metric in enumerate(metrics):
            paired.append([*combo,metric,float(d[j]),*bootstrap_ci(b[:,j])])
        if criterion=="cost":
            lam=float(setting)
            paired.append([*combo,"joint_cost",float(d[1]+lam*d[0]),*bootstrap_ci(b[:,1]+lam*b[:,0])])
    save_table("heldout_levels.csv",("criterion","setting","family","score","metric"),levels)
    save_table("heldout_paired_contrasts.csv",("criterion","setting","family","metric"),paired)
    return len(levels),len(paired)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots",action="store_true",help="render S1 and S2 after all numeric checks pass")
    args=parser.parse_args()
    meta=json.loads((HERE/"manifest.json").read_text(encoding="utf-8"))
    required = [DATA / name for name in meta["data_sha256"]]
    required += [REF / name for name in ("key_results.json", "transfer_matrix.csv",
                                          "heldout_levels.csv", "heldout_paired_contrasts.csv")]
    missing = [path.relative_to(HERE).as_posix() for path in required if not path.is_file()]
    if missing:
        parser.error("Missing inputs: " + ", ".join(missing) + ". download and extract the named reproduction ZIP from https://github.com/l2602424848-bit/eeg-trial-count-calibration/releases/latest.")
    for f,h in meta["data_sha256"].items():
        assert sha256((DATA/f).read_bytes()).hexdigest()==h,f
    expected=json.loads((REF/"key_results.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    a=table1(expected["table1_source_check"])
    b=table2(expected["table2_recomputed"])
    c=table5(expected["table5_and_s2_recomputed"])
    n_s1=s1()
    n_s2_levels,n_s2_contrasts=s2()
    result=dict(status="PASS",table1=a,table2=b,table5=c,s1_rows=n_s1,s2_level_rows=n_s2_levels,
                s2_contrast_rows=n_s2_contrasts)
    (OUT/"result_check.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if args.plots:
        for plot in ("plot_s1.py","plot_s2.py"):
            runpy.run_path(str(HERE/plot),run_name="__main__")
    print("PASS:",OUT/"result_check.json")

