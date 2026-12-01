"""Render the revised main Figs. 1, 3 and 4 from the archived figure data."""
from pathlib import Path
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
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
TEAL="#00866B"
PURPLE="#6C3483"
ZERO="#555555"

mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "mathtext.fontset":"dejavusans","font.size":7.1,"axes.labelsize":7.5,
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,
    "axes.edgecolor":INK,"axes.labelcolor":INK,"text.color":INK,
    "xtick.color":INK,"ytick.color":INK,"xtick.major.size":2.8,"ytick.major.size":2.8,
    "legend.fontsize":6.9,"legend.frameon":False,"pdf.fonttype":42,"savefig.facecolor":"white",
})


def csv(folder, name):
    return pd.read_csv(folder / (name + ".csv"))


def panel(ax, letter):
    ax.text(0, 1.075, letter, transform=ax.transAxes, fontsize=8, weight="bold",
            ha="left", va="bottom")


def cases(folder):
    metadata = json.loads((folder / "retrieval_cases.json").read_text(encoding="utf-8-sig"))
    scores = csv(folder, "retrieval_case_scores")
    result = {}
    for concept in (81,32):
        row = next(c for c in metadata["cases"] if c["concept"] == concept)
        ordered = scores.loc[scores.concept_index0==concept].sort_values("rank")
        assert len(ordered)==200 and np.all(np.diff(ordered.cosine_score)<=0)
        for t in ("1","80"):
            weights=np.exp((ordered.cosine_score-ordered.cosine_score.max())/metadata["temperatures"][t])
            np.testing.assert_allclose(ordered[f"p_T{t}"],weights/weights.sum(),rtol=0,atol=1e-12)
        result[concept] = row, ordered
    return result


def figure1(folder):
    f=plt.figure(figsize=(6.5,4.44))
    f.subplots_adjust(left=.092,right=.989,bottom=.093,top=.975)
    grid=f.add_gridspec(2,2,height_ratios=(1.20,1),hspace=.18,wspace=.26)
    a=f.add_subplot(grid[0,:])
    top=a.get_position()
    a.set_position([.006,top.y0,.988,top.height])
    a.set_axis_off()
    a.text(0,1.027,"a",transform=a.transAxes,fontsize=8,weight="bold",va="bottom")

    ink, border, neutral = INK, "#CBD5E1", "#F4F6F8"
    warm, cool = "#D95F02", "#1F78B4"
    stages=[(.006,.135,"Viewed image"),(.169,.227,"Average EEG\n"+r"$k=1,\ldots,80$"),
            (.425,.159,"Frozen EEG and\nimage encoders"),(.613,.163,"200 cosine\nscores"),
            (.810,.184,"Softmax ("+r"$s/T$"+")")]

    def label(x,y,text,*,weight="normal",color=ink,size=7):
        a.text(x,y,text,transform=a.transAxes,ha="center",va="center",
               fontsize=size,weight=weight,color=color,linespacing=1.22)

    def box(x,y,w,h,fill=neutral,edge=border):
        patch=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.001,rounding_size=0.015",
                             transform=a.transAxes,facecolor=fill,edgecolor=edge,lw=.65,clip_on=False)
        a.add_patch(patch)

    def arrow(start,end,color=ink):
        patch=FancyArrowPatch(start,end,transform=a.transAxes,arrowstyle="-|>",
                              mutation_scale=7,lw=.72,color=color,shrinkA=0,shrinkB=0)
        a.add_patch(patch)

    for x,w,text in stages:
        box(x,.865,w,.134)
        label(x+w/2,.934,text,weight="bold")
    for (x,w,_),(nxt,_,_) in zip(stages,stages[1:]):
        arrow((x+w+.003,.934),(nxt-.003,.934))

    image=a.inset_axes([.033,.480,.081,.351])
    with Image.open(folder/"thumbnails"/"81_0.png") as thumb:
        image.imshow(thumb)
    image.set_axis_off()

    head=a.inset_axes([.035,.208,.077,.247])
    head.set(xlim=(0,1),ylim=(0,1),aspect="equal")
    head.set_axis_off()
    vertices=[(.34,.06),(.33,.28),(.18,.37),(.12,.57),(.08,.76),(.21,.91),(.43,.94),
              (.70,.97),(.84,.78),(.81,.62),(.92,.49),(.92,.46),(.81,.42),(.82,.32),
              (.74,.20),(.61,.22),(.62,.06)]
    codes=[MplPath.MOVETO]+[MplPath.CURVE4]*12+[MplPath.CURVE4]*3+[MplPath.LINETO]
    head.add_patch(PathPatch(MplPath(vertices,codes),facecolor="none",edgecolor=ink,lw=.94))
    head.scatter([.24,.20,.25],[.70,.59,.47],s=11,c=cool,linewidths=0,zorder=3)
    head.plot([.66,.70],[.61,.61],color=ink,lw=.85,solid_capstyle="round")
    arrow((.074,.479),(.074,.452))
    label(.075,.165,"17 posterior channels")
    arrow((.118,.330),(.164,.330))

    box(.169,.180,.227,.649,"#F8FAFC")
    a.plot([.182,.200],[.755,.755],color=cool,lw=1.4,transform=a.transAxes)
    a.plot([.285,.303],[.755,.755],color=warm,lw=.8,alpha=.65,transform=a.transAxes)
    label(.243,.755,"80 trials")
    label(.347,.755,"1 trial")
    wave=a.inset_axes([.210,.282,.168,.391])
    with np.load(folder/"eeg_epochs_display.npz") as eeg:
        names=list(eeg["channels"])
        ix=[names.index(ch) for ch in ("O1","Oz","O2")]
        times=eeg["time_ms"]/1000
        single=eeg["example_single"][ix]
        mean=eeg["example_80"][ix]
    max_abs=max(np.abs(single).max(),np.abs(mean).max())
    space=2.05*max_abs
    for j,(one,avg) in enumerate(zip(single,mean)):
        y=space*(2-j)
        wave.plot(times,one+y,c=warm,lw=.8,alpha=.65)
        wave.plot(times,avg+y,c=cool,lw=1.4)
    wave.set(xlim=(0,1),ylim=(-max_abs,2*space+max_abs))
    wave.set_axis_off()
    for j,channel in enumerate(("O1","Oz","O2")):
        y=(space*(2-j)+max_abs)/(2*space+2*max_abs)
        label(.192,.282+.391*y,channel)
    label(.283,.228,"0–1 s after stimulus",size=7)

    box(.425,.181,.159,.648,"#F8FAFC")
    label(.505,.752,"EEG encoder",weight="bold")
    label(.505,.659,r"$f_\theta$",size=7.6)
    for y,col,text,math in [(.508,cool,"Multi-trial mean",r"$z_i^{\mathrm{eeg}}(H)$"),
                            (.326,warm,"Single-trial query",r"$z_i^{\mathrm{eeg}}(1)$")]:
        arrow((.398,y),(.424,y),col)
        label(.505,y+.031,text)
        label(.505,y-.047,math,size=7.6)
        arrow((.586,y),(.612,y),col)

    for j in range(3):
        pic=a.inset_axes([.620+.050*j,.641,.044,.163])
        with Image.open(folder/"thumbnails"/f"81_{j+1}.png") as thumb:
            pic.imshow(thumb)
        pic.set_axis_off()
    label(.695,.604,"Frozen CLIP gallery")
    arrow((.695,.566),(.695,.537))
    box(.613,.223,.163,.314,"#F8FAFC")
    label(.695,.451,r"Cosine score $s_{ij}(k)$",weight="bold",size=7.5)
    label(.695,.361,r"$\langle z_i^{\mathrm{eeg}}(k),z_j^{\mathrm{img}}\rangle$",size=7.7)
    a.plot([.777,.793,.793],[.334,.334,.662],transform=a.transAxes,lw=.72,color=ink)
    arrow((.793,.662),(.808,.662),warm)
    arrow((.793,.334),(.808,.334),cool)
    label(.695,.267,"Single-trial scores")

    _,p=cases(folder)[81]
    box(.810,.507,.184,.313,"#FFF5F5","#EDCCBA")
    label(.902,.768,r"Static $T_{80}$ transfer",weight="bold",size=7.5)
    label(.902,.662,r"Fitted at $k=80$")
    label(.902,.551,r"Applied at $k=1$",color="#A23F04")
    box(.810,.181,.184,.304,"#EFF6FF","#BFD5EA")
    label(.902,.443,"Two-anchor schedule",weight="bold")
    label(.902,.344,r"$T(k)=\sqrt{b+a/k}$",size=8)
    label(.902,.224,r"Evaluated at $k=1$",color="#165C89")

    box(.007,.024,.986,.087,"#F4F6F8")
    label(.500,.068,"Averaging changes the query. Temperature scaling preserves rank for fixed scores.")
    b,c=[f.add_subplot(grid[1,i]) for i in range(2)]
    for ax,letter in zip((b,c),"bc"):
        panel(ax,letter)
    x=np.geomspace(1,80,150)
    b.plot(x,1/x,color=GRAY,lw=1.1,ls="--",label=r"Trial noise, $1/k$")
    v=csv(folder,"normalized_variance").sort_values("k")
    b.plot(v.k,v.var_ratio_median,c=TEAL,lw=1.15,marker="o",ms=2.8,label="Score-margin variance")
    b.set(xscale="log", xlabel=r"Trials, $k$", ylabel="Relative variance",ylim=(0,1.08))
    b.set_xticks([1,4,16,80],["1","4","16","80"])
    b.minorticks_off()
    b.legend(loc="upper right",handlelength=1.25)
    p=p.head(5)
    rank=np.arange(1,6)
    for j,(col,color,label) in enumerate((("p_T80",warm,"Static (80 trials)"),
                                         ("p_T1",cool,"Fitted (1 trial)"))):
        positions=rank+(j-.5)*.34
        probabilities=100*p[col].to_numpy()
        c.bar(positions,probabilities,width=.32,color=color,label=label)
        c.text(positions[0]+.11*j,probabilities[0]+.8,f"{probabilities[0]:.1f}%",
               ha="center",va="bottom",color=color,fontsize=7,weight="bold")
    c.set(xlabel="Fixed candidate rank",ylabel="Probability (%)",xticks=rank,ylim=(0,47))
    c.legend(loc="upper right")
    return f


def panel_letter(fig, ax, letter, y=.925):
    fig.text(ax.get_position().x0, y, letter, fontsize=9, fontweight="bold",
             va="center", ha="left")


def figure4(data):
    fig, (forest, sensitivity) = plt.subplots(
        1, 2, figsize=(6.5, 2.46), gridspec_kw={"width_ratios": [.52, .48]}
    )
    fig.subplots_adjust(left=.125, right=.975, bottom=.218, top=.835, wspace=.42)
    for letter, ax in zip("ab", (forest, sensitivity)):
        panel_letter(fig, ax, letter)

    slices = ["main(k=3/6/12)", "k=3", "k=6", "k=12", "k=32"]
    labels = ["Pooled", r"$k=3$", r"$k=6$", r"$k=12$", r"$k=32^{*}$"]
    restricted = (pd.read_csv(data / "budget_comparisons.csv")
                  .query("metric == 'brier' and comparison == 'h16-single16'")
                  .set_index("slice").loc[slices])
    np.testing.assert_allclose(restricted.obs.round(3), [-4.251, .285, -2.140, -10.899, -22.589])
    y = np.arange(len(labels))
    for i in y[::2]:
        forest.axhspan(i - .5, i + .5, color="#F7F9FB", linewidth=0)
    forest.axvline(0, color=ZERO, lw=.8, linestyle="--")
    for i, row in enumerate(restricted.itertuples()):
        forest.errorbar(row.obs, i, xerr=[[row.obs-row.lo],[row.hi-row.obs]],
                        fmt="D" if i == 0 else "o", ms=4.5, lw=1.2, capsize=2.8,
                        color=BLUE if i == 0 else INK,
                        mfc="white" if i == len(labels)-1 else None)
    forest.set(xlim=(-38, 3), xticks=[-30, -20, -10, 0],
               yticks=y, yticklabels=labels, ylim=(len(y)-.5, -.5),
               xlabel="Δ Top-1 Brier score (‰)")
    forest.tick_params(axis="y", length=0, pad=4)
    forest.set_title(r"Two anchors vs. joint ($H=16$)", fontsize=8, pad=3)

    subsets = pd.read_csv(data / "budget_and_baselines_summary.csv").query(
        "cohort == 'all_eight' and scope == 'pooled_3_6_12'"
    )
    sensitivity.axhline(0, color=ZERO, lw=.95, linestyle="--")
    for contrast, label, color, marker, shift in [
        ("h16_minus_single16", "vs. joint temperature", BLUE, "o", -1.55),
        ("h16_n_minus_h16_100", "vs. 100 concepts", PURPLE, "s", 1.55),
    ]:
        rows = subsets.loc[subsets["contrast"].eq(contrast)].sort_values("n")
        np.testing.assert_array_equal(rows["n"], [10, 20, 40, 60, 100])
        est = rows["estimate_permille"].to_numpy()
        sensitivity.errorbar(rows["n"] + shift, est,
                             yerr=[est - rows["lo"], rows["hi"] - est],
                             fmt=marker + "-", color=color, ms=4.1, lw=1.15,
                             elinewidth=1.1, capsize=3, label=label)
    sensitivity.set(xlim=(5, 107), ylim=(-8.9, 6.0), xticks=[10, 20, 40, 60, 100],
                    yticks=[-8, -4, 0, 4], xlabel="Calibration concepts",
                    ylabel="ΔBrier score (‰)")
    sensitivity.set_title("Sensitivity to calibration set size", fontsize=8, pad=3)
    sensitivity.legend(loc="upper right", borderaxespad=.35, handlelength=1.4,
                       handletextpad=.5, labelspacing=.35)
    return fig


def figure3(folder):
    f,axes=plt.subplots(1,3,figsize=(6.5,2.25))
    f.subplots_adjust(left=.105,right=.982,bottom=.197,top=.843,wspace=.28)
    axes[1].sharey(axes[0])
    allfits=csv(folder,"direct_temperatures").query("split == 'orig'")
    for j,(ax,model,label,color) in enumerate(zip(axes,["ubp","eegnet"],["EEGProjectLayer","EEGNet"],[BLUE,RUST])):
        panel(ax,"ab"[j])
        sampled=allfits[allfits.model==model]
        assert sampled.subject.nunique()==8 and (sampled.temperature>0).all()
        curves=[]
        anchor_ratios=[]
        x=np.geomspace(1,80,200)
        for _,group in sampled.groupby("subject"):
            t=group.set_index("k").temperature
            assert t.loc[1]>t.loc[80]
            anchor_ratios.append(t.loc[1]/t.loc[80])
            a=(t.loc[1]**2-t.loc[80]**2)/(1-1/80)
            b=t.loc[1]**2-a
            assert b>0
            curves.append(np.sqrt(b+a/x))
            ax.scatter(group.k,group.temperature,c=color,s=14,alpha=.35,linewidths=0)
        med=sampled.groupby("k").temperature.median().sort_index()
        ax.plot(med.index,med.values,ls="none",marker="o",ms=3,c=color,label="Per-count median")
        ax.plot(x,np.median(curves,axis=0),c="#222222",lw=1.6,label="Two-anchor fit")
        ax.set(xscale="log",xlabel=r"Trials, $k$")
        ratio=np.mean(anchor_ratios)
        assert round(ratio,2)==(2.27,2.14)[j]
        ax.text(.97,.68,rf"Mean $T_1/T_{{80}}$ = {ratio:.2f}",transform=ax.transAxes,
                ha="right",va="top",fontsize=7)
        ax.set_title(label,fontsize=8,pad=3)
        ax.set_xticks([1,3,8,16,32,80],["1","3","8","16","32","80"])
        ax.minorticks_off()
    axes[0].set_ylabel("Fitted temperature")
    axes[1].legend(loc="upper right",handlelength=1.3,fontsize=7.5)
    axes[1].tick_params(labelleft=False)
    c=axes[2]
    panel(c,"c")
    v=csv(folder,"normalized_variance").sort_values("k")
    for j,(key,label,color) in enumerate([("var_ratio","Margin variance",TEAL),("T2_ratio","T²(k)",BLUE)]):
        c.fill_between(v.k,v[key+"_q25"],v[key+"_q75"],color=color,alpha=.18,lw=0)
        c.plot(v.k,v[key+"_median"],c=color,marker="os"[j],ms=2.7,label=label,lw=1.1)
    c.set(xscale="log",xlabel=r"Trials, $k$",ylabel=r"Normalized to $k=1$")
    c.set_xticks([1,3,6,12,32],["1","3","6","12","32"])
    c.minorticks_off()
    c.legend(loc="upper right",fontsize=7.5,handlelength=1.5)
    for ax in axes:
        ax.tick_params(labelsize=7.5)
        ax.xaxis.label.set_size(7.5)
        ax.yaxis.label.set_size(7.5)
    return f


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for number, build in ((1, figure1), (3, figure3), (4, figure4)):
        fig = build(DATA)
        for suffix in ("png", "pdf"):
            fig.savefig(OUT / f"Fig_{number}.{suffix}", dpi=450)
        plt.close(fig)
