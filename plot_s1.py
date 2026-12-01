"""Plot the full signed confidence–accuracy transfer matrices from the result CSV."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

here = Path(__file__).resolve().parent/"results"
source = pd.read_csv(here/"transfer_matrix.csv").query("metric == 'gap_pp'")
datasets = (("THINGS-all","THINGS-EEG2",8,80),("Alljoined","Alljoined-1.6M",4,79))
plot_rows = source[source.cohort.isin([x[0] for x in datasets])]
limit = 5 * np.ceil(plot_rows.estimate.abs().max()/5)
cmap = LinearSegmentedColormap.from_list("confidence", ["#275B81","#F8FAFC","#A44633"])
norm = TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                     "font.size":8,"pdf.fonttype":42,"axes.unicode_minus":True})
fig,axes = plt.subplots(1,2,figsize=(7.2,3.45),layout="constrained")
for letter,(cohort,label,n,top),ax in zip("ab",datasets,axes):
    counts = [1,3,6,12,16,32,top]
    v = (source[source.cohort==cohort].pivot(index="source_count",columns="query_count",values="estimate")
            .reindex(index=counts,columns=counts).to_numpy())
    assert np.isfinite(v).all()
    im = ax.imshow(v,norm=norm,cmap=cmap)
    for yy,xx in np.ndindex(v.shape):
        val = v[yy,xx]
        t = f"{val:+.1f}" if abs(val)>=0.05 else "0.0"
        ax.text(xx,yy,t.replace("-","−"),ha="center",va="center",
                color="white" if abs(val)>0.57*limit else "#172433",fontsize=7.4)
    for i in range(len(counts)):
        ax.add_patch(Rectangle((i-.48,i-.48),.96,.96,linewidth=.7,fill=False,edgecolor="#374659"))
    ax.set_xticks(np.arange(len(counts)),counts)
    ax.set_yticks(np.arange(len(counts)),counts)
    ax.set_xlabel("EEG trials per evaluated query")
    ax.set_ylabel("EEG trials per calibration query")
    ax.set_title(f"{letter}   {label}  ({n} participants)",loc="left",fontweight="bold",pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0,pad=3)
fig.colorbar(im,ax=axes,shrink=.78,pad=.025,label="Mean confidence − accuracy (pp)")
for extension in ("pdf","png"):
    fig.savefig(here/f"temperature_transfer.{extension}",dpi=300,facecolor="white")

