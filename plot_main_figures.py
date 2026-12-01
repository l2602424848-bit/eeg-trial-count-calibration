"""Render the revised main Figs. 2 and 6 from the archived figure data."""
from pathlib import Path
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"figure_data"
OUT=ROOT/"figures"
INK="#243347"
BLUE="#2D6D91"
RUST="#B25737"
GRAY="#596674"
GREEN="#267553"
GRID="#DEE5EB"

mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "mathtext.fontset":"dejavusans","font.size":7.1,"axes.labelsize":7.5,
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,
    "axes.edgecolor":INK,"axes.labelcolor":INK,"text.color":INK,
    "xtick.color":INK,"ytick.color":INK,"xtick.major.size":2.8,"ytick.major.size":2.8,
    "legend.fontsize":6.9,"legend.frameon":False,"pdf.fonttype":42,"savefig.facecolor":"white",
})

def title(fig,x,y,panel,text):
    fig.text(x,y,panel,weight="bold",fontsize=9,ha="left",va="center")
    fig.text(x+.029,y,text,weight="bold",fontsize=8.2,ha="left",va="center")

def figure2():
    f=plt.figure(figsize=(6.5,2.48))
    title(f,.035,.941,"a","One query, same ranking")
    title(f,.48,.941,"b","Temperature transfer in both directions")
    cat_meta=json.loads((DATA/"retrieval_cases.json").read_text(encoding="utf-8-sig"))
    cat=next(c for c in cat_meta["cases"] if c["concept"]==32)
    scores=pd.read_csv(DATA/"retrieval_case_scores.csv").query("concept_index0==32").sort_values("rank")
    np.testing.assert_array_equal(scores["rank"],np.arange(1,201))
    assert cat["target_rank"]==3
    assert scores.iloc[2].candidate_path==cat["target_path"]
    assert "/00106_lamb/" in scores.iloc[0].candidate_path
    for k in ("80","1"):
        logits=scores["cosine_score"].to_numpy()
        z=np.exp((logits-logits.max())/cat_meta["temperatures"][k])
        np.testing.assert_allclose(scores[f"p_T{k}"],z/z.sum(),rtol=0,atol=1e-12)
    for slot,label in enumerate(("Stimulus","Rank 1","Rank 2","Rank 3 (target)")):
        img=f.add_axes((.042+.096*slot,.544,.084,.267))
        with Image.open(DATA/"thumbnails"/f"32_{slot}.png") as file:
            img.imshow(file.convert("RGB"),aspect="equal")
        img.set_title(label,pad=2,fontsize=6.7 if slot==3 else 7)
        img.set(xticks=[],yticks=[])
        for spine in img.spines.values():
            spine.set_visible(slot==3)
            spine.set_color(GREEN)
            spine.set_linewidth(1.65)
    bars=f.add_axes((.052,.18,.352,.238))
    for row,value,label,color in zip([1,0],100*scores.iloc[0][["p_T80","p_T1"]].to_numpy(dtype=float),
                                     (r"Static $T_{80}$",r"Fitted $T_1$"),(RUST,BLUE)):
        bars.barh(row,value,height=.37,color=color)
        bars.text(0,row+.30,label,ha="left",va="bottom",fontsize=6.5)
        bars.text(value+1.1,row,f"{value:.1f}%",ha="left",va="center",
                  fontsize=7,weight="bold",color=color)
    bars.set(xlim=(0,46),ylim=(-.40,1.58),xticks=[0,10,20,30,40],yticks=[],
             xlabel="Top-1 confidence for Lamb (%)")
    bars.spines["left"].set_visible(False)

    ax=f.add_axes((.555,.18,.405,.655))
    table=pd.read_csv(DATA/"transfer_matrix.csv")
    specs=(("THINGS-all",80,1,3.42),("THINGS-all",1,80,2.57),
           ("Alljoined",79,1,1.26),("Alljoined",1,79,.41))
    for cohort,source,query,y in specs:
        selected=table[(table.cohort==cohort)&(table.source_count==source)&
                       (table.query_count==query)&(table.metric=="gap_pp")]
        assert len(selected)==1
        p=selected.iloc[0]
        col=RUST if source>query else BLUE
        ax.plot(p.estimate,y,"o",color=col,ms=2.6,mfc="white",mew=.85,zorder=3)
        ax.errorbar(p.estimate,y,xerr=[[p.estimate-p.lo95],[p.hi95-p.estimate]],
                    color=col,fmt="none",lw=.85,capsize=2.0,zorder=4)
        ax.text(1,y,f"{p.estimate:+.2f}".replace("-","−"),transform=ax.get_yaxis_transform(),
                ha="right",va="center",color=col,weight="bold")
    for y,label in ((4.02,"THINGS-EEG2"),(1.93,"Alljoined-1.6M")):
        ax.text(.01,y,label,transform=ax.get_yaxis_transform(),weight="bold",va="center")
    ax.axhline(2.17,color=GRID,lw=.6,zorder=0)
    ax.axvline(0,color=GRAY,lw=.75,ls="--",zorder=1)
    ax.set(xlim=(-36,34),ylim=(0,4.22),xticks=[-30,-20,-10,0,10,20,30],
           yticks=[s[-1] for s in specs],yticklabels=[f"{s[1]} → {s[2]}" for s in specs],
           xlabel="Confidence minus accuracy (pp)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=4)
    ax.grid(axis="x",color=GRID,lw=.54,zorder=0)
    ax.set_axisbelow(True)
    return f

def figure6():
    f=plt.figure(figsize=(6.5,3.94))
    title(f,.045,.963,"a","Query composition at 50% coverage")
    title(f,.55,.963,"b","Single-path stopping replay")
    title(f,.045,.427,"c","Error–trial trade-off with count-dependent thresholds")
    a=f.add_axes((.177,.561,.295,.244))
    mixed=pd.read_csv(DATA/"mixed_counts.csv").query("mix=='balanced'").set_index("rule")
    keys=["fixed80","single6","nearest6","piece6","sat2"]
    values=mixed.loc[keys,[f"accepted_share_k{k}" for k in (1,3,6,12,80)]].to_numpy()
    np.testing.assert_allclose(values.sum(axis=1),100)
    palette=("#AD6248","#D6AA86","#CDCBC6","#8DB3C5","#326883")
    for j,(k,color) in enumerate(zip((1,3,6,12,80),palette)):
        a.barh(np.arange(5),values[:,j],height=.57,left=values[:,:j].sum(axis=1),
               color=color,edgecolor="white",lw=.55,label=str(k))
    a.set(yticks=range(5),yticklabels=[r"Static $T_{80}$","Joint temperature","Nearest anchor","Six anchors","Two anchors"],
          ylim=(4.55,-.55),xlim=(0,100),xticks=(0,25,50,75,100),xlabel="Share of accepted queries (%)")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y",length=0)
    a.legend(title="Trials per query",ncol=5,loc="lower left",bbox_to_anchor=(-.03,1.03),
             borderaxespad=0,title_fontsize=6.5,handlelength=.9,columnspacing=.6)

    b=f.add_axes((.592,.561,.359,.259))
    trajectory=pd.read_csv(DATA/"trajectory_source.csv").query("subject=='sub-07' and k<=12")
    b.axhline(.4,color=GRAY,lw=.8,ls=":",label="Threshold 0.40")
    for method,col,marker,label in (("fixed80",RUST,"x",r"Static $T_{80}$"),
                                    ("h16",BLUE,"o","Two-anchor")):
        line=trajectory[trajectory.arm==method].sort_values("k")
        assert list(line.k)==list(range(1,13))
        crossing=line[line.confidence>=.4].iloc[0]
        assert (int(crossing.k),bool(crossing.correct_at_stop))==((3,False) if method=="fixed80" else (10,True))
        b.plot(line.k,line.confidence,color=col,lw=1.15,ls="--" if method=="fixed80" else "-",label=label)
        b.plot(crossing.k,crossing.confidence,color=col,marker=marker,ms=5,mew=1.15,
               mfc="white",ls="none")
    b.set(xlim=(.8,12.2),ylim=(0,.82),xticks=(1,3,6,9,12),yticks=(0,.2,.4,.6,.8),
          xlabel="Trials in one replay path",ylabel="Top-1 confidence")
    lines,labels=b.get_legend_handles_labels()
    b.legend(lines[1:]+lines[:1],labels[1:]+labels[:1],loc="lower left",bbox_to_anchor=(-.01,1.025),
             ncol=3,borderaxespad=0,columnspacing=.53,handlelength=1.1,fontsize=6.5)

    c=f.add_axes((.103,.124,.848,.238))
    level=pd.read_csv(DATA/"heldout_levels.csv")
    selected=level[(level.criterion=="budget")&(level.family=="varying")]
    for code,color,marker,label in (("fixed80",RUST,"s",r"Static $T_{80}$"),
                                    ("h16",BLUE,"o","Two-anchor")):
        p=selected[selected.score==code].pivot(index="setting",columns="metric",values="estimate").sort_index()
        assert len(p)==8
        assert p.index.to_list()==[1.,8.,12.,16.,20.,24.,28.,32.]
        c.plot(p.mean_trials,100*p.stop_error,lw=1.12,ls="--" if code=="fixed80" else "-",marker=marker,
               ms=4.0,mfc="white" if code=="fixed80" else color,color=color,
               label=label,zorder=4 if code=="fixed80" else 3)
    c.set(xlim=(0,33),xticks=(1,8,16,24,32),ylim=(62,97),yticks=(65,75,85,95),
          xlabel="Mean trials to final decision",ylabel="Final error (%)")
    c.grid(axis="y",color=GRID,lw=.55)
    c.set_axisbelow(True)
    c.legend(loc="upper right",ncol=2,handlelength=1.7,columnspacing=1.1)
    return f

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    for number,plot in ((2,figure2),(6,figure6)):
        fig=plot()
        for suffix in ("png","pdf"):
            fig.savefig(OUT/f"Fig_{number}.{suffix}",dpi=450)
        plt.close(fig)

