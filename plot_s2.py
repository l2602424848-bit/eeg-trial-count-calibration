"""Render development-locked operating points and paired cost contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent/"results"
data=pd.read_csv(root/"heldout_levels.csv")
diff=pd.read_csv(root/"heldout_paired_contrasts.csv")
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],"font.size":8,
                     "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.2,2.72),layout="constrained",
                         gridspec_kw={"width_ratios":[1.5,1]})
colors={"fixed80":"#52616e","h16":"#23719a"}
names={"fixed80":r"Static $T_{80}$","h16":"Two-anchor"}
view=data[data.criterion=="budget"].pivot(index=["score","family","setting"],columns="metric",values="estimate")
for (score,family),g in view.groupby(level=[0,1]):
    ls,m=("--","s") if family=="constant" else ("-","o")
    ax.plot(g.mean_trials,100*g.stop_error,ls,color=colors[score],lw=1.35,marker=m,ms=3,
            mfc="white" if family=="constant" else colors[score],
            label=f"{names[score]}, {family}")
ax.set(xlabel="Mean trials to final decision",ylabel="Final error (%)",xticks=[1,8,16,24,32])
ax.grid(axis="y",alpha=.2)
ax.legend(loc="upper right",frameon=False,fontsize=7)
ax.set_title("a   Development-locked policies",loc="left",fontweight="bold")
p=diff.query("metric=='joint_cost' and family=='varying'").sort_values("setting").reset_index(drop=True)
x=np.arange(len(p))
bx.axhline(0,color="#64748b",lw=.75,ls="--")
bx.errorbar(x,100*p.estimate,yerr=np.array([100*(p.estimate-p.lo95),100*(p.hi95-p.estimate)]),
            lw=1.1,fmt="o",ms=3.7,color=colors["h16"],capsize=2.4)
bx.set_xticks(x,[f"{100*v:g}" for v in p.setting])
bx.set_xlabel("Trial penalty (pp per trial)")
bx.set_ylabel("Two-anchor − static joint cost (pp)")
bx.set_title("b   Same threshold family",loc="left",fontweight="bold")
for ext in ("pdf","png"):
    fig.savefig(root/f"stopping_operating_curves.{ext}",dpi=300,facecolor="white")


