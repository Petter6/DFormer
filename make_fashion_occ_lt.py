"""Long-tailed (imbalanced) variant van make_fashion_occ.py.

Idee: kies K kledingklassen (default 5). Alle geordende paren (achter, voor) tussen die klassen
komen in de trainset voor: K*(K-1) combinaties (K=5 -> 20). Elk stuk komt dus met elk ander stuk
voor, zowel als voor- als achterstuk. De aantallen per combinatie zijn scheef verdeeld (long tail),
in een willekeurige (seed-)volgorde van de combinaties. De testset is uniform over dezelfde
combinaties, zodat je per combinatie kunt zien of zeldzame combinaties ook geleerd worden.

Verdeling (--verdeling):
  zipf     n_r ∝ (r+1)^(-alpha) voor rang r, deterministisch (default, alpha = 1.0)
  power    CEConv-stijl: x ~ Power(a) op [0,1], n ∝ x, gesorteerd; met seed (reproduceerbaar)
  uniform  gebalanceerde controle (zelfde combinaties, gelijke aantallen)
Aantallen worden afgerond met largest-remainder: ze tellen precies op tot n, elke combinatie >= 1.

Klassen: --klassen 1 3 7 8 0 (FashionMNIST 0..9), anders --n_klassen willekeurig met --seed.

Uitvoer per grootte n: FashionMetOccLT_{n}/ en FashionZonderOccLT_{n}/ (zelfde formaat en
varianten als make_fashion_occ.py), met meta.csv (+ kolommen combi, rang), counts.csv en combi_freq.png
(trainaantallen per combinatie, van vaak naar zeldzaam = de tail).

Gebruik (naast make_fashion_occ.py zetten):
    python make_fashion_occ_lt.py --out datasets --sizes 100 --n_klassen 5
    python make_fashion_occ_lt.py --klassen 0 1 3 7 8 --verdeling zipf --alpha 1.5
"""

import argparse
import csv
import os

import numpy as np

from make_fashion_occ import KLASSEN, load_fashion, maak_scene, save


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="datasets")
    p.add_argument("--data_root", default="fashion_raw")
    p.add_argument("--sizes", type=int, nargs="+", default=[100])
    p.add_argument("--n_klassen", type=int, default=5)
    p.add_argument("--klassen", type=int, nargs="+", default=None,
                   help="FashionMNIST-klassen 0..9 (overschrijft --n_klassen)")
    p.add_argument("--verdeling", choices=["zipf", "power", "uniform"], default="zipf")
    p.add_argument("--alpha", type=float, default=1.0, help="zipf-exponent")
    p.add_argument("--a", type=float, default=0.3, help="power-parameter (CEConv: 0.3)")
    p.add_argument("--test_per_combi", type=int, default=15)
    # scène-instellingen, zelfde als make_fashion_occ.py
    p.add_argument("--canvas", type=int, default=224)
    p.add_argument("--item_size", type=float, nargs=2, default=[0.55, 0.75])
    p.add_argument("--overlap", type=float, nargs=2, default=[0.25, 0.6])
    p.add_argument("--mask_thr", type=float, default=0.05)
    p.add_argument("--fill_holes", default=True, action=argparse.BooleanOptionalAction)
    p.add_argument("--depth", choices=["informative", "constant"], default="informative")
    p.add_argument("--depth_front", type=int, default=1)
    p.add_argument("--depth_back", type=int, default=128)
    p.add_argument("--rand_px", type=float, default=10)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def kies_combis(args, rng):
    """Alle geordende paren tussen de gekozen klassen, in willekeurige volgorde (= rang in de tail)."""
    if args.klassen:
        klassen = list(args.klassen)
    else:
        klassen = sorted(int(k) for k in rng.choice(10, args.n_klassen, replace=False))
    if len(set(klassen)) != len(klassen) or not all(0 <= k <= 9 for k in klassen) or len(klassen) < 2:
        raise ValueError(f"ongeldige klassen {klassen}")
    combis = [(a, b) for a in klassen for b in klassen if a != b]
    combis = [combis[i] for i in rng.permutation(len(combis))]
    return klassen, combis


def gewichten(k, args, rng):
    if args.verdeling == "zipf":
        w = (np.arange(k) + 1.0) ** (-args.alpha)
    elif args.verdeling == "power":
        w = np.sort(rng.power(args.a, size=k))[::-1]
    else:
        w = np.ones(k)
    return w / w.sum()


def verdeel(n, w):
    """Largest remainder: precies n, elke combinatie minimaal 1."""
    k = len(w)
    if n < k:
        raise ValueError(f"n={n} < aantal combinaties {k}")
    basis = np.ones(k, int)
    rest = n - k
    ruw = w * rest
    extra = np.floor(ruw).astype(int)
    over = rest - extra.sum()
    extra[np.argsort(-(ruw - extra), kind="stable")[:over]] += 1
    return basis + extra


def plot_freq(counts, combis, pad, titel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tekst, tekst2, blauw = "#191919", "#666666", "#257de0"
    namen = [f"{KLASSEN[a]} → {KLASSEN[b]}" for a, b in combis]
    y = np.arange(len(combis))
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(combis) + 1.4))
    staven = ax.barh(y, counts, height=0.7, color=blauw)
    for s, c in zip(staven, counts):
        ax.text(c + counts.max() * 0.01, s.get_y() + s.get_height() / 2, f"{c}",
                va="center", fontsize=8, color=tekst)
    ax.set_yticks(y, namen, fontsize=8, color=tekst)
    ax.invert_yaxis()  # vaakste bovenaan
    ax.set_xlabel("aantal trainbeelden   (label: achter → voor)", color=tekst2, fontsize=9)
    ax.set_title(titel, loc="left", fontsize=10, color=tekst)
    for kant in ("top", "right"):
        ax.spines[kant].set_visible(False)
    for kant in ("left", "bottom"):
        ax.spines[kant].set_color("#cccccc")
    ax.tick_params(colors=tekst2)
    ax.xaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(pad, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    klassen, combis = kies_combis(args, rng)
    print(f"klassen: {[KLASSEN[k] for k in klassen]} -> {len(combis)} combinaties")
    w = gewichten(len(combis), args, rng)

    train_imgs, train_labels = load_fashion(args.data_root, train=True)
    test_imgs, test_labels = load_fashion(args.data_root, train=False)
    idx_tr = [np.flatnonzero(train_labels == k) for k in range(10)]
    idx_te = [np.flatnonzero(test_labels == k) for k in range(10)]

    # Genest: per combinatie één pool van de maximale lengte; kleinere n nemen een prefix
    counts_per_n = {n: verdeel(n, w) for n in args.sizes}
    max_per_combi = np.max(np.stack(list(counts_per_n.values())), axis=0)
    rng_tr = np.random.default_rng(args.seed + 10)
    pools = [[maak_scene(c, train_imgs, idx_tr, args, rng_tr) for _ in range(m)]
             for c, m in zip(combis, max_per_combi)]

    # Uniforme test: elke combinatie even vaak
    rng_te = np.random.default_rng(args.seed + 11)
    test_samples = [(c, maak_scene(c, test_imgs, idx_te, args, rng_te))
                    for c in combis for _ in range(args.test_per_combi)]

    rang = {c: r for r, c in enumerate(combis)}
    for n in sorted(args.sizes):
        counts = counts_per_n[n]
        train_samples = []
        for c, m, pool in zip(combis, counts, pools):
            train_samples += [(c, s) for s in pool[:m]]
        perm = np.random.default_rng(args.seed + 12).permutation(len(train_samples))
        train_samples = [train_samples[i] for i in perm]

        for variant, prefix in (("normaal", "FashionMetOccLT"), ("cut", "FashionZonderOccLT")):
            root = os.path.join(args.out, f"{prefix}_{n}")
            for sub in ("RGB", "Label", "Depth", "Region", "Rand"):
                os.makedirs(os.path.join(root, sub), exist_ok=True)
            tr_regels, tr_meta = save(train_samples, root, 0, "train", variant)
            te_regels, te_meta = save(test_samples, root, n, "test", variant)
            for naam, regels in (("train.txt", tr_regels), ("test.txt", te_regels)):
                with open(os.path.join(root, naam), "w") as f:
                    f.write("\n".join(regels) + "\n")

            with open(os.path.join(root, "meta.csv"), "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["idx", "split", "klasse_achter", "label_achter", "klasse_voor",
                             "label_voor", "overlap", "zichtbaar_achter", "rand_pixels",
                             "combi", "rang"])
                for m, (c, _) in zip(tr_meta + te_meta, train_samples + test_samples):
                    wr.writerow(m + [f"{c[0]}-{c[1]}", rang[c]])

            with open(os.path.join(root, "counts.csv"), "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["rang", "combi", "achter", "voor", "train", "train_frac", "test"])
                for r, (c, m) in enumerate(zip(combis, counts)):
                    wr.writerow([r, f"{c[0]}-{c[1]}", KLASSEN[c[0]], KLASSEN[c[1]], int(m),
                                 round(m / n, 3), args.test_per_combi])

            titel = (f"{prefix}_{n}: trainverdeling ({args.verdeling}"
                     + (f", alpha={args.alpha}" if args.verdeling == "zipf" else "")
                     + (f", a={args.a}" if args.verdeling == "power" else "")
                     + f", ratio {counts.max() / counts.min():.0f}:1)")
            plot_freq(counts, combis, os.path.join(root, "combi_freq.png"), titel)

        per_klasse = {k: int(sum(m for c, m in zip(combis, counts) if k in c)) for k in klassen}
        print(f"n={n}: aantallen per combinatie {counts.tolist()}")
        print(f"       per klasse (voor+achter): " + ", ".join(f"{KLASSEN[k]} {v}" for k, v in per_klasse.items()))


if __name__ == "__main__":
    main()