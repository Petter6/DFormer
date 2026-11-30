"""Plot per (achter, voor)-combinatie: aandeel in de trainset (staven, linker as) en de
accuracy op de testset (lijn, rechter as). Combinaties van vaak (links) naar zeldzaam (rechts).

Invoer:
  dataset  map van de dataset (met meta.csv en counts.csv), bv. datasets/FashionMetOccLT_100
  csv      een of meer per_beeld-CSV's (epoch, fn, regio, goed, totaal)

Meerdere CSV's van dezelfde setup die alleen in seed verschillen (_s0, _s1, ...) worden
gemiddeld; de spreiding (std over seeds) komt als band om de lijn.

Metriek (--metriek):
  macc     gemiddelde klasse-accuracy binnen de combinatie: achtergrond, achterste klasse,
           voorste klasse (in de Zonder-variant alleen achtergrond + achterste klasse)
  behind / infront / border / alles   pixel-accuracy binnen die regio

Gebruik:
  python plot_per_combi.py datasets/FashionMetOccLT_100 per_beeld/FashionMetOccLT_100_*.csv
  python plot_per_combi.py datasets/FashionMetOccLT_100 per_beeld/*.csv --epoch 2000 --metriek behind
"""

import argparse
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KLASSEN = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
KLEUREN = ["#257de0", "#e8731a", "#1aa37a", "#a855f7", "#d6336c", "#8a6d1f"]
BALK = "#c9d1db"
TEKST, TEKST2 = "#191919", "#666666"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("csv", nargs="+")
    p.add_argument("--epoch", type=int, default=None, help="default: laatste epoch in elke CSV")
    p.add_argument("--metriek", default="macc",
                   choices=["macc", "behind", "infront", "border", "alles"])
    p.add_argument("--uit", default=None, help="default: combi_<metriek>.png")
    return p.parse_args()


def idx_uit_fn(fn):
    getallen = re.findall(r"\d+", os.path.basename(str(fn)))
    return int(getallen[-1])


def label_van(pad):
    naam = os.path.basename(pad)
    if "_nomask" in naam:
        return "RGB"
    if "_mask" in naam:
        return "RGB-D"
    return naam


def setup_van(pad):
    """Bestandsnaam zonder seed (en zonder eventuele run-id erachter)."""
    naam = os.path.splitext(os.path.basename(pad))[0]
    return re.sub(r"_s\d+.*$", "", naam)


def score_per_combi(pad, meta, metriek, epoch):
    df = pd.read_csv(pad)
    ep = df["epoch"].max() if epoch is None else epoch
    df = df[df["epoch"] == ep]
    if df.empty:
        raise ValueError(f"{pad}: geen rijen voor epoch {ep}")
    df = df.assign(idx=df["fn"].map(idx_uit_fn))
    n_voor = len(df)
    df = df.merge(meta[["idx", "combi"]], on="idx")
    print(f"{os.path.basename(pad)}: epoch {ep}, {n_voor} rijen, {len(df)} gekoppeld aan meta.csv "
          f"(voorbeeld fn {pd.read_csv(pad)['fn'].iloc[0]!r} -> idx {idx_uit_fn(pd.read_csv(pad)['fn'].iloc[0])}; "
          f"test-idx in meta {meta['idx'].min()}..{meta['idx'].max()})")
    if df.empty:
        raise ValueError("geen enkele fn gekoppeld aan een test-idx in meta.csv: klopt de datasetmap?")
    som = df.groupby(["combi", "regio"])[["goed", "totaal"]].sum().unstack("regio")

    if metriek != "macc":
        acc = som[("goed", metriek)] / som[("totaal", metriek)]
        return 100 * acc, ep

    zonder = "Zonder" in os.path.basename(pad)
    g, t = som["goed"], som["totaal"]
    acc_achter = g["behind"] / t["behind"]
    if zonder:
        # voorste stuk is daar achtergrond: achtergrond = alles - behind
        acc_bg = (g["alles"] - g["behind"]) / (t["alles"] - t["behind"])
        macc = (acc_bg + acc_achter) / 2
    else:
        rest_g = g["alles"] - g["behind"] - g["infront"]
        rest_t = t["alles"] - t["behind"] - t["infront"]
        acc_bg = rest_g / rest_t
        acc_voor = g["infront"] / t["infront"]
        macc = (acc_bg + acc_achter + acc_voor) / 3
    return 100 * macc, ep


def main():
    args = parse_args()
    meta = pd.read_csv(os.path.join(args.dataset, "meta.csv"))
    meta = meta[meta["split"] == "test"]
    counts = pd.read_csv(os.path.join(args.dataset, "counts.csv")).sort_values("rang")
    volgorde = counts["combi"].tolist()

    # Per setup de scores van alle seeds verzamelen
    setups, epochs = {}, set()
    for pad in args.csv:
        score, ep = score_per_combi(pad, meta, args.metriek, args.epoch)
        print(score.round(1).to_string())
        ontbreekt = set(volgorde) - set(score.dropna().index)
        if ontbreekt:
            print(f"  LET OP: geen score voor {sorted(ontbreekt)}")
        epochs.add(int(ep))
        setups.setdefault(setup_van(pad), {"label": label_van(pad), "scores": []})
        setups[setup_van(pad)]["scores"].append(score.reindex(volgorde))

    x = np.arange(len(volgorde))
    namen = [f"{KLASSEN[int(a)]} → {KLASSEN[int(b)]}" for a, b in (c.split("-") for c in volgorde)]

    fig, ax1 = plt.subplots(figsize=(max(7, 0.45 * len(volgorde) + 2), 4.6))
    ax1.bar(x, 100 * counts["train_frac"], width=0.65, color=BALK, zorder=1)
    ax1.set_ylabel("aandeel in trainset (%)", color=TEKST2)
    ax1.set_xticks(x, namen, rotation=55, ha="right", fontsize=8, color=TEKST)
    ax1.set_xlim(-0.6, len(x) - 0.4)

    ax2 = ax1.twinx()
    for i, (setup, info) in enumerate(sorted(setups.items())):
        s = np.vstack([sc.to_numpy() for sc in info["scores"]])
        gem = np.nanmean(s, axis=0)
        kleur = KLEUREN[i % len(KLEUREN)]
        n = s.shape[0]
        label = (info["label"] if len(setups) == len({v["label"] for v in setups.values()})
                 else setup) + (f" (n={n} seeds)" if n > 1 else "")
        ax2.plot(x, gem, color=kleur, lw=2, marker="o", ms=5, label=label, zorder=3)
        if n > 1:
            sd = np.nanstd(s, axis=0)
            ax2.fill_between(x, gem - sd, gem + sd, color=kleur, alpha=0.15, lw=0, zorder=2)
    ax2.set_ylabel(f"{args.metriek} op testset (%)", color=TEKST2)
    ax2.set_ylim(0, 100)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        for kant in ("left", "right", "bottom"):
            ax.spines[kant].set_color("#cccccc")
        ax.tick_params(colors=TEKST2)
    ax2.yaxis.grid(True, color="#eeeeee")
    ax2.legend(loc="upper right", frameon=False, fontsize=8)

    ep_txt = ", ".join(str(e) for e in sorted(epochs))
    ax1.set_title(f"{os.path.basename(os.path.normpath(args.dataset))}: {args.metriek} per combinatie "
                  f"(epoch {ep_txt})   staven = trainaandeel, lijn = {args.metriek}",
                  loc="left", fontsize=10, color=TEKST)
    fig.tight_layout()
    uit = args.uit or f"combi_{args.metriek}.png"
    fig.savefig(uit, dpi=150)
    print(f"opgeslagen: {uit}")


if __name__ == "__main__":
    main()