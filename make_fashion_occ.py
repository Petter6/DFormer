"""Occlusie-dataset uit FashionMNIST: twee kledingstukken per scène die elkaar deels overlappen,
op verschillende diepte. In DFormer-formaat (RGB/, Label/, Depth/, train.txt, test.txt).

Scène:   zwarte achtergrond met daarop twee grijswaarde-kledingstukken van verschillende klassen.
         Het voorste stuk bedekt een deel van het achterste (overlap gecontroleerd via --overlap).
Labels:  0 = achtergrond, 1..10 = klasse 0..9 (zichtbaar stuk per pixel; het voorste wint).
         -> num_classes = 11, gt_transform = False, background (ignore) = 255
Diepte:  achtergrond 254, achterste stuk --depth_back (128), voorste stuk --depth_front (1).
         --depth constant: overal 254 (geen diepte-informatie, als controleconditie).
Kleur:   geen kleur. Achtergrond zwart (0); kledingstukken met hun originele FashionMNIST-
         grijswaarden (0..255, niet herschaald). Donkere stof kan dus net zo zwart zijn als de
         achtergrond. De grens tussen voor en achter blijkt alleen uit textuur/vorm.
         RGB-bestanden hebben 3 identieke kanalen.
Gaten:   --fill_holes (default aan): volledig omsloten gaten in een kledingstuk (donkere stof onder
         --mask_thr) worden opgevuld; openingen naar buiten (bv. tussen broekspijpen) blijven open.
Regio's: Region/  per pixel 0 = achtergrond, 1 = achterste stuk (zichtbaar deel), 2 = voorste stuk.
         Rand/    1 = occlusierand: pixels binnen --rand_px (10) pixels van de grens tussen voorste stuk
                  en zichtbaar achterste stuk, aan beide kanten; anders 0. De buitenrand tegen de
                  achtergrond telt niet mee. Onafhankelijk van --depth, dus gelijk voor alle condities.

Drie varianten per aanroep (zelfde scènes, zelfde split, zelfde indices):
  FashionMetOcc_{n}    normaal: voorste stuk zichtbaar voor het achterste.
  FashionZonderOcc_{n} "uitgesneden": het voorste stuk wordt overal zwart (achtergrond), label 0
                     (achtergrond) en achtergronddiepte (254). Het achterste stuk heeft dus een gat
                     op precies de plek waar het in de normale variant bedekt is. Zo meet je het
                     effect van een voorste object t.o.v. alleen het weggesneden achterste object.
  FashionCleanOcc_{n} "clean": alleen het achterste stuk, volledig zichtbaar (geen voorste stuk,
                     geen gat). Label = achterste klasse op het hele stuk, diepte --depth_back.
  Region/ en Rand/ zijn in alle varianten identiek (dezelfde pixelverzamelingen), zodat je per
  regio direct kunt vergelijken. In de Cut-variant hebben regio 2 en de voorzijde van de rand
  label 0 (achtergrond). In de Clean-variant is regio 2 het deel van het achterste stuk dat in
  de andere varianten verborgen is (label = achterste klasse); de voorzijde van de rand ook.

Klassen FashionMNIST: 0 T-shirt, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt,
                      7 Sneaker, 8 Bag, 9 Ankle boot

Gebruik:
    python make_fashion_occ.py --out datasets --sizes 512
    -> datasets/FashionMetOcc_100/, FashionZonderOcc_100/, FashionCleanOcc_100/ ... elk met meta.csv
"""

import argparse
import csv
import os

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt

KLASSEN = [
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="datasets")
    p.add_argument(
        "--data_root",
        default="fashion_raw",
        help="waar torchvision FashionMNIST downloadt/vindt",
    )
    p.add_argument("--sizes", type=int, nargs="+", default=[100, 200, 500])
    p.add_argument("--test_size", type=int, default=300)
    p.add_argument("--canvas", type=int, default=224)
    p.add_argument(
        "--item_size",
        type=float,
        nargs=2,
        default=[0.55, 0.75],
        help="langste zijde van een stuk als fractie van het canvas (min max)",
    )
    p.add_argument(
        "--overlap",
        type=float,
        nargs=2,
        default=[0.25, 0.6],
        help="fractie van het achterste stuk dat door het voorste bedekt wordt (min max)",
    )
    p.add_argument(
        "--mask_thr",
        type=float,
        default=0.05,
        help="pixels met helderheid boven deze drempel horen bij het kledingstuk",
    )
    p.add_argument(
        "--fill_holes",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="omsloten gaten in een kledingstuk opvullen (--no-fill_holes om uit te zetten)",
    )
    p.add_argument(
        "--depth", choices=["informative", "constant"], default="informative"
    )
    p.add_argument("--depth_front", type=int, default=1)
    p.add_argument("--depth_back", type=int, default=128)
    p.add_argument(
        "--rand_px",
        type=float,
        default=10,
        help="breedte van de occlusierand in pixels, aan elke kant van de grens",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_fashion(root, train):
    from torchvision.datasets import FashionMNIST

    ds = FashionMNIST(root, train=train, download=True)
    return np.asarray(ds.data, dtype=np.uint8), np.asarray(ds.targets, dtype=np.int64)


def schaal_item(bron, args, rng):
    """Bijsnijden tot de inhoud en schalen (aspect behouden) naar een willekeurige grootte."""
    rijen, kolommen = np.flatnonzero(bron.any(axis=1)), np.flatnonzero(bron.any(axis=0))
    bron = bron[rijen[0] : rijen[-1] + 1, kolommen[0] : kolommen[-1] + 1]
    lang = rng.uniform(*args.item_size) * args.canvas
    schaal = lang / max(bron.shape)
    h, w = max(1, round(bron.shape[0] * schaal)), max(1, round(bron.shape[1] * schaal))
    return (
        np.asarray(Image.fromarray(bron).resize((w, h), Image.BILINEAR), np.float32)
        / 255.0
    )


def plaats(intensiteit, y, x, c):
    """Zet een item-uitsnede op een leeg canvas op positie (y, x)."""
    vol = np.zeros((c, c), np.float32)
    h, w = intensiteit.shape
    vol[y : y + h, x : x + w] = intensiteit
    return vol


def maak_scene(klassen, imgs, idx_per_class, args, rng, max_pogingen=500):
    """Twee stukken (achter, voor) met overlap binnen --overlap.
    Geeft (normaal, cut, clean, region, rand, info) met elke variant = (rgb, label, depth).
    """
    c = args.canvas
    while True:
        items = [
            schaal_item(imgs[rng.choice(idx_per_class[k])], args, rng) for k in klassen
        ]
        for _ in range(max_pogingen):
            vlakken = []
            for it in items:
                h, w = it.shape
                y, x = rng.integers(0, c - h + 1), rng.integers(0, c - w + 1)
                vlakken.append(plaats(it, y, x, c))
            achter, voor = vlakken
            m_achter, m_voor = achter > args.mask_thr, voor > args.mask_thr
            if args.fill_holes:
                m_achter, m_voor = binary_fill_holes(m_achter), binary_fill_holes(
                    m_voor
                )
            overlap = (m_achter & m_voor).sum() / max(m_achter.sum(), 1)
            if args.overlap[0] <= overlap <= args.overlap[1]:
                break
        else:
            continue  # met deze groottes lukt het niet: nieuwe items/groottes proberen
        break

    grijs = np.zeros((c, c), np.float32)  # zwarte achtergrond
    label = np.zeros((c, c), np.uint8)
    depth = np.full((c, c), 254, np.uint8)

    # Achter eerst, dan voor eroverheen. Helderheid = originele FashionMNIST-intensiteit (0..255).
    for intens, masker, klasse, diepte in (
        (achter, m_achter, klassen[0], args.depth_back),
        (voor, m_voor, klassen[1], args.depth_front),
    ):
        grijs[masker] = (255 * intens)[masker]
        label[masker] = klasse + 1
        if args.depth == "informative":
            depth[masker] = diepte

    # Regio's: 0 = achtergrond, 1 = zichtbaar achterste stuk, 2 = voorste stuk
    zicht_achter = m_achter & ~m_voor
    region = np.zeros((c, c), np.uint8)
    region[zicht_achter] = 255
    region[m_voor] = 0

    # Occlusierand: zichtbaar-achter-pixels dicht bij het voorste stuk, en voorste-stuk-pixels
    # dicht bij het zichtbare achterste stuk (Euclidische afstand <= rand_px)
    afst_tot_voor = distance_transform_edt(~m_voor)
    afst_tot_achter = distance_transform_edt(~zicht_achter)
    rand = (
        (zicht_achter & (afst_tot_voor <= args.rand_px))
        | (m_voor & (afst_tot_achter <= args.rand_px))
    ).astype(np.uint8)

    zichtbaar_achter = (label == klassen[0] + 1).sum() / max(m_achter.sum(), 1)
    info = {
        "overlap": round(float(overlap), 3),
        "zichtbaar_achter": round(float(zichtbaar_achter), 3),
        "rand_pixels": int(rand.sum()),
    }
    # Cut-variant: voorste stuk wordt achtergrond (zwart, label 0, achtergronddiepte)
    grijs_cut, label_cut, depth_cut = grijs.copy(), label.copy(), depth.copy()
    grijs_cut[m_voor] = 0
    label_cut[m_voor] = 0
    depth_cut[m_voor] = 254

    # Clean-variant: alleen het achterste stuk, volledig (zwart eromheen, achtergronddiepte)
    grijs_clean = np.zeros((c, c), np.float32)
    label_clean = np.zeros((c, c), np.uint8)
    depth_clean = np.full((c, c), 254, np.uint8)
    grijs_clean[m_achter] = (255 * achter)[m_achter]
    label_clean[m_achter] = klassen[0] + 1
    if args.depth == "informative":
        depth_clean[m_achter] = args.depth_back

    def naar_rgb(g):
        g = g.round().astype(np.uint8)
        return np.stack([g, g, g], axis=-1)  # 3 identieke kanalen

    normaal = (naar_rgb(grijs), label, depth)
    cut = (naar_rgb(grijs_cut), label_cut, depth_cut)
    clean = (naar_rgb(grijs_clean), label_clean, depth_clean)
    return normaal, cut, clean, region, rand, info


def build_split(n, imgs, labels, args, rng):
    idx_per_class = [np.flatnonzero(labels == k) for k in range(10)]
    # Elke klasse komt voor als voor- én als achterstuk; daarna uniform, altijd twee verschillende klassen
    paren = [
        (k, (k + 1 + rng.integers(9)) % 10) for k in rng.permutation(10)
    ]  # garantie achter
    paren += [
        ((k + 1 + rng.integers(9)) % 10, k) for k in rng.permutation(10)
    ]  # garantie voor
    while len(paren) < n:
        a, b = rng.choice(10, size=2, replace=False)
        paren.append((int(a), int(b)))
    return [
        (paar, maak_scene(paar, imgs, idx_per_class, args, rng)) for paar in paren[:n]
    ]


def save(samples, root, start_idx, split, variant):
    regels, meta = [], []
    for i, ((achter, voor), (normaal, cut, clean, region, rand, info)) in enumerate(
        samples, start=start_idx
    ):
        rgb, label, depth = {"normaal": normaal, "cut": cut, "clean": clean}[variant]
        Image.fromarray(rgb).save(os.path.join(root, "RGB", f"{i}.png"))
        Image.fromarray(label).save(os.path.join(root, "Label", f"{i}.png"))
        Image.fromarray(depth).save(os.path.join(root, "Depth", f"{i}.png"))
        Image.fromarray(region).save(os.path.join(root, "Region", f"{i}.png"))
        Image.fromarray(rand).save(os.path.join(root, "Rand", f"{i}.png"))
        regels.append(f"RGB/{i}.png\tLabel/{i}.png")
        meta.append(
            [
                i,
                split,
                KLASSEN[achter],
                achter + 1,
                KLASSEN[voor],
                voor + 1,
                info["overlap"],
                info["zichtbaar_achter"],
                info["rand_pixels"],
            ]
        )
    return regels, meta


def main():
    args = parse_args()
    if min(args.sizes) < 20:
        raise ValueError(
            "Elke trainset moet >= 20 beelden hebben (elke klasse 1x voor en 1x achter)."
        )

    train_imgs, train_labels = load_fashion(args.data_root, train=True)
    test_imgs, test_labels = load_fashion(args.data_root, train=False)

    # Genest: kleinere trainsets zijn prefixen van de grootste; testset identiek voor alle groottes
    train_pool = build_split(
        max(args.sizes),
        train_imgs,
        train_labels,
        args,
        np.random.default_rng(args.seed),
    )
    test_pool = build_split(
        args.test_size,
        test_imgs,
        test_labels,
        args,
        np.random.default_rng(args.seed + 1),
    )

    for n in sorted(args.sizes):
        for variant, prefix in (
            ("normaal", "FashionMetOcc"),
            ("cut", "FashionZonderOcc"),
            ("clean", "FashionCleanOcc"),
        ):
            root = os.path.join(args.out, f"{prefix}_{n}")
            for sub in ("RGB", "Label", "Depth", "Region", "Rand"):
                os.makedirs(os.path.join(root, sub), exist_ok=True)

            tr_regels, tr_meta = save(train_pool[:n], root, 0, "train", variant)
            te_regels, te_meta = save(test_pool, root, n, "test", variant)
            for naam, regels in (("train.txt", tr_regels), ("test.txt", te_regels)):
                with open(os.path.join(root, naam), "w") as f:
                    f.write("\n".join(regels) + "\n")
            with open(os.path.join(root, "meta.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "idx",
                        "split",
                        "klasse_achter",
                        "label_achter",
                        "klasse_voor",
                        "label_voor",
                        "overlap",
                        "zichtbaar_achter",
                        "rand_pixels",
                    ]
                )
                w.writerows(tr_meta + te_meta)

            ov = np.array([m[6] for m in tr_meta])
            print(
                f"{prefix}_{n}: overlap gemiddeld {ov.mean():.2f} (min {ov.min():.2f}, max {ov.max():.2f})"
            )


if __name__ == "__main__":
    main()
