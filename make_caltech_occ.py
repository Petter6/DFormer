"""Occlusie-dataset zoals make_fashion_occ.py, met dino's uit Caltech-101 als voorste object.

Standaard (--achter fashion): het ACHTERSTE object is een FashionMNIST-kledingstuk, het VOORSTE
object een Caltech-101-object (default: 10 klassen, zie STANDAARD_KLASSEN, o.a. brontosaurus).
  labels: 0 = achtergrond, 1..10 = FashionMNIST-klasse 0..9, 11.. = Caltech-klassen
  -> num_classes = 11 + aantal Caltech-klassen (21 met de 10 standaardklassen), ignore 255.
Met --achter caltech zijn beide objecten Caltech-objecten (labels 1..K, num_classes K+1).

Scènes worden gemaakt met maak_scene/save uit make_fashion_occ.py, dus dezelfde drie varianten
(Met/Zonder/Clean), Region/Rand, meta.csv en DFormer-formaat:
  <prefix>MetOcc_<n>    kledingstuk met een Caltech-object ervoor
  <prefix>ZonderOcc_<n> kledingstuk met een gat in de vorm van het voorste object
  <prefix>CleanOcc_<n>  alleen het volledige kledingstuk
  <prefix>VoorOcc_<n>   alleen het voorste object (kledingstuk weg: zwart, label 0, diepte 254);
                        labels hernummerd naar 1..K (K Caltech-klassen) -> num_classes = K+1
  <prefix>PaarsOcc_<n>  zoals MetOcc, maar het voorste object is helemaal paars (--paars) en
                        álle voorste objecten krijgen hetzelfde label (11; bij --achter caltech K+1)
                        -> num_classes = 12 voor deze variant

Caltech-objecten worden met de contourannotaties (obj_contour) uit de foto geknipt en grijs
gemaakt. Het masker komt uit de contour: pixels binnen de contour krijgen minimaal een helderheid
net boven --mask_thr (zeer donkere dino-pixels worden dus héél iets opgehelderd), erbuiten 0.
Per Caltech-klasse gaat --test_frac van de objecten alleen naar de testset; FashionMNIST-train-
beelden alleen naar train, FashionMNIST-test-beelden alleen naar test.

Data:
  FashionMNIST: wordt via torchvision gedownload naar --data_root (zoals make_fashion_occ.py).
  Caltech-101 : caltech-101.zip van https://data.caltech.edu/records/mzrjq-6wc02, uitpakken en
                101_ObjectCategories.tar.gz + Annotations.tar daarin uitpakken
                -> caltech_raw/caltech-101/{101_ObjectCategories,Annotations}/<klasse>/...

Gebruik (naast make_fashion_occ.py zetten):
    python make_caltech_occ.py --out datasets --sizes 512
    -> datasets/FashionCaltechMetOcc_512/, FashionCaltechZonderOcc_512/, FashionCaltechCleanOcc_512/
"""

import argparse
import csv
import glob
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import loadmat

import make_fashion_occ as mfo

# 10 Caltech-101-klassen voor het voorste object: duidelijke, verschillende silhouetten,
# met contourannotaties en niets dat op kleding lijkt.
STANDAARD_KLASSEN = [
    "brontosaurus",
    "stegosaurus",
    "elephant",
    "kangaroo",
    "rhino",
    "llama",
    "dolphin",
    "scorpion",
    "helicopter",
    "car_side",
]

# Een paar Caltech-klassen hebben in Annotations/ een andere mapnaam (zelfde mapping als torchvision)
ANNOTATIE_MAP = {
    "Faces": "Faces_2",
    "Faces_easy": "Faces_3",
    "Motorbikes": "Motorbikes_16",
    "airplanes": "Airplanes_Side_2",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--caltech_root",
        default="caltech_raw/caltech-101",
        help="map met 101_ObjectCategories/ en Annotations/",
    )
    p.add_argument(
        "--klassen",
        nargs="+",
        default=STANDAARD_KLASSEN,
        help="Caltech-101-klassen (mapnamen) voor het voorste object",
    )
    p.add_argument(
        "--achter",
        choices=["fashion", "caltech"],
        default="fashion",
        help="achterste object: FashionMNIST (default) of ook Caltech",
    )
    p.add_argument(
        "--data_root", default="fashion_raw", help="FashionMNIST-map (torchvision)"
    )
    p.add_argument(
        "--prefix",
        default=None,
        help="naam van de uitvoermappen: <prefix>MetOcc_<n> (default FashionCaltech of Caltech)",
    )
    p.add_argument(
        "--test_frac",
        type=float,
        default=0.3,
        help="fractie van de objecten per klasse die alleen in de testset komt",
    )
    p.add_argument(
        "--flip",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="objecten willekeurig horizontaal spiegelen (meer variatie)",
    )
    p.add_argument(
        "--paars",
        type=int,
        nargs=3,
        default=[128, 0, 128],
        help="RGB-kleur van het voorste object in de Paars-variant",
    )
    p.add_argument("--out", default="datasets")
    p.add_argument("--sizes", type=int, nargs="+", default=[512])
    p.add_argument("--test_size", type=int, default=300)
    p.add_argument("--canvas", type=int, default=224)
    p.add_argument("--item_size", type=float, nargs=2, default=[0.55, 0.75])
    p.add_argument("--overlap", type=float, nargs=2, default=[0.25, 0.6])
    p.add_argument("--mask_thr", type=float, default=0.05)
    p.add_argument("--fill_holes", default=True, action=argparse.BooleanOptionalAction)
    p.add_argument(
        "--depth", choices=["informative", "constant"], default="informative"
    )
    p.add_argument("--depth_front", type=int, default=1)
    p.add_argument("--depth_back", type=int, default=128)
    p.add_argument("--rand_px", type=float, default=10)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def knip_object(img_pad, ann_pad, mask_thr):
    """Grijs object binnen de contour, 0 erbuiten, strak bijgesneden (uint8)."""
    grijs = np.asarray(Image.open(img_pad).convert("L"), np.float32)
    ann = loadmat(ann_pad)
    box = np.asarray(ann["box_coord"]).ravel()  # [y1, y2, x1, x2] (1-gebaseerd)
    cont = np.asarray(ann["obj_contour"], np.float64)  # 2 x N, relatief t.o.v. de box
    xs = cont[0] + box[2] - 1
    ys = cont[1] + box[0] - 1
    masker_img = Image.new("L", (grijs.shape[1], grijs.shape[0]), 0)
    ImageDraw.Draw(masker_img).polygon(list(zip(xs, ys)), fill=1, outline=1)
    masker = np.asarray(masker_img, bool)
    if masker.sum() < 50:
        return None
    ondergrens = (
        np.ceil(255 * mask_thr) + 1
    )  # zodat maak_scene het masker exact terugvindt
    obj = np.where(masker, np.maximum(grijs, ondergrens), 0).astype(np.uint8)
    rijen, kolommen = np.flatnonzero(masker.any(1)), np.flatnonzero(masker.any(0))
    return obj[rijen[0] : rijen[-1] + 1, kolommen[0] : kolommen[-1] + 1]


def laad_klassen(args, rng):
    """Geeft (train_objs, train_labels, test_objs, test_labels) als lijsten van uint8-uitsnedes."""
    tr_o, tr_l, te_o, te_l = [], [], [], []
    for k, naam in enumerate(args.klassen):
        beeldmap = os.path.join(args.caltech_root, "101_ObjectCategories", naam)
        annmap = os.path.join(
            args.caltech_root, "Annotations", ANNOTATIE_MAP.get(naam, naam)
        )
        beelden = sorted(glob.glob(os.path.join(beeldmap, "*.jpg")))
        if not beelden:
            raise SystemExit(
                f"geen beelden gevonden in {beeldmap} (klopt --caltech_root?)"
            )
        if not os.path.isdir(annmap):
            raise SystemExit(f"annotatiemap ontbreekt: {annmap}")
        objs = []
        for b in beelden:
            nr = os.path.splitext(os.path.basename(b))[0].split("_")[-1]
            ann = os.path.join(annmap, f"annotation_{nr}.mat")
            if os.path.exists(ann):
                o = knip_object(b, ann, args.mask_thr)
                if o is not None:
                    objs.append(o)
        if len(objs) < 4:
            raise SystemExit(
                f"te weinig geannoteerde objecten voor '{naam}' ({len(objs)})"
            )
        perm = rng.permutation(len(objs))
        n_test = max(1, int(round(args.test_frac * len(objs))))
        for j, i in enumerate(perm):
            (te_o if j < n_test else tr_o).append(objs[i])
            (te_l if j < n_test else tr_l).append(k)
        print(
            f"{naam}: {len(objs)} objecten ({len(objs) - n_test} train, {n_test} test)"
        )
    return tr_o, np.array(tr_l), te_o, np.array(te_l)


class Objecten:
    """Fashion-beelden (array N x 28 x 28) gevolgd door Caltech-uitsnedes; index i < N -> fashion.
    Indexeerbaar zoals imgs[i] in maak_scene. Caltech-objecten worden optioneel gespiegeld.
    """

    def __init__(self, fashion, caltech, flip, rng):
        self.fashion = fashion if fashion is not None else np.zeros((0, 1, 1), np.uint8)
        self.caltech, self.flip, self.rng = caltech, flip, rng

    def __getitem__(self, i):
        i, n = int(i), len(self.fashion)
        if i < n:
            return self.fashion[i]
        o = self.caltech[i - n]
        return o[:, ::-1].copy() if self.flip and self.rng.random() < 0.5 else o


def build_split(n, fashion, f_labels, cal_objs, cal_labels, args, rng):
    """Paren (achter, voor). Klasse-indices: fashion 0..9, Caltech 10.. (of 0.. bij --achter caltech)."""
    K = len(args.klassen)
    nf = 0 if fashion is None else len(fashion)
    if args.achter == "fashion":
        achter_kl, voor_kl = list(range(10)), [10 + k for k in range(K)]
        labels = np.concatenate([f_labels, 10 + cal_labels])
    else:
        achter_kl = voor_kl = list(range(K))
        labels = cal_labels
    imgs = Objecten(fashion, cal_objs, args.flip, rng)
    n_kl = max(labels) + 1
    idx_per_class = [np.flatnonzero(labels == k) for k in range(n_kl)]

    def kies_voor(a):
        opties = [v for v in voor_kl if v != a]
        return int(opties[rng.integers(len(opties))])

    def kies_achter(v):
        opties = [a for a in achter_kl if a != v]
        return int(opties[rng.integers(len(opties))])

    # Elke achter-klasse en elke voor-klasse minstens één keer; daarna uniform
    paren = [(int(a), kies_voor(a)) for a in rng.permutation(achter_kl)]
    paren += [(kies_achter(v), int(v)) for v in rng.permutation(voor_kl)]
    while len(paren) < n:
        a = int(achter_kl[rng.integers(len(achter_kl))])
        paren.append((a, kies_voor(a)))
    rng.shuffle(paren)
    return [
        (paar, mfo.maak_scene(paar, imgs, idx_per_class, args, rng))
        for paar in paren[:n]
    ]


def extra_varianten(sample, fg_label, paars, voor_offset):
    """Maakt uit één scène de varianten 'voor' (alleen voorste object) en 'paars'
    (voorste object volledig paars, één gezamenlijk voorgrondlabel)."""
    normaal, cut, clean, region, rand, info = sample
    rgb, label, depth = normaal
    m_voor = (
        region == 2
    )  # voorste object (wordt als laatste getekend, dus volledig zichtbaar)

    # Alleen voorgrond: achterste object weg (zwart, label 0, achtergronddiepte)
    rgb_v = np.zeros_like(rgb)
    rgb_v[m_voor] = rgb[m_voor]
    # labels van het voorste object hernummerd naar 1..K (geen lege klassen in deze variant)
    label_v = np.where(m_voor, label.astype(np.int16) - voor_offset, 0).astype(np.uint8)
    depth_v = np.where(m_voor, depth, 254).astype(np.uint8)

    # Paars: zelfde scène, voorste object helemaal paars en altijd label fg_label
    rgb_p = rgb.copy()
    rgb_p[m_voor] = np.array(paars, np.uint8)
    label_p = label.copy()
    label_p[m_voor] = fg_label

    return (
        {
            "normaal": normaal,
            "cut": cut,
            "clean": clean,
            "voor": (rgb_v, label_v, depth_v),
            "paars": (rgb_p, label_p, depth.copy()),
        },
        region,
        rand,
        info,
    )


def save(samples, root, start_idx, split, variant, fg_label, voor_offset):
    regels, meta = [], []
    for i, ((achter, voor), (varianten, region, rand, info)) in enumerate(
        samples, start=start_idx
    ):
        rgb, label, depth = varianten[variant]
        Image.fromarray(rgb).save(os.path.join(root, "RGB", f"{i}.png"))
        Image.fromarray(label).save(os.path.join(root, "Label", f"{i}.png"))
        Image.fromarray(depth).save(os.path.join(root, "Depth", f"{i}.png"))
        Image.fromarray(region).save(os.path.join(root, "Region", f"{i}.png"))
        Image.fromarray(rand).save(os.path.join(root, "Rand", f"{i}.png"))
        regels.append(f"RGB/{i}.png\tLabel/{i}.png")
        if variant == "paars":
            naam_voor, label_voor = "voorgrond", fg_label
        elif variant == "voor":
            naam_voor, label_voor = mfo.KLASSEN[voor], voor + 1 - voor_offset
        else:
            naam_voor, label_voor = mfo.KLASSEN[voor], voor + 1
        meta.append(
            [
                i,
                split,
                mfo.KLASSEN[achter],
                achter + 1,
                naam_voor,
                label_voor,
                info["overlap"],
                info["zichtbaar_achter"],
                info["rand_pixels"],
            ]
        )
    return regels, meta


VARIANTEN = (
    ("normaal", "MetOcc"),  # achterste kledingstuk + voorste object
    (
        "cut",
        "ZonderOcc",
    ),  # achterste kledingstuk met gat in de vorm van het voorste object
    ("clean", "CleanOcc"),  # alleen het volledige achterste kledingstuk
    ("voor", "VoorOcc"),  # alleen het voorste object
    (
        "paars",
        "PaarsOcc",
    ),  # zoals MetOcc, maar voorste object paars met één voorgrondlabel
)


def main():
    args = parse_args()
    if args.achter == "caltech" and len(args.klassen) < 2:
        raise SystemExit("met --achter caltech zijn minstens 2 klassen nodig")
    prefix = args.prefix or (
        "FashionCaltech" if args.achter == "fashion" else "Caltech"
    )
    if args.achter == "fashion":
        mfo.KLASSEN = list(mfo.KLASSEN[:10]) + list(args.klassen)  # namen voor meta.csv
        n_classes = 11 + len(args.klassen)
    else:
        mfo.KLASSEN = list(args.klassen)
        n_classes = len(args.klassen) + 1

    tr_o, tr_l, te_o, te_l = laad_klassen(args, np.random.default_rng(args.seed + 7))
    if args.achter == "fashion":
        f_tr, fl_tr = mfo.load_fashion(args.data_root, train=True)
        f_te, fl_te = mfo.load_fashion(args.data_root, train=False)
    else:
        f_tr = fl_tr = f_te = fl_te = None
        fl_tr = fl_te = np.zeros(0, np.int64)

    train_pool = build_split(
        max(args.sizes), f_tr, fl_tr, tr_o, tr_l, args, np.random.default_rng(args.seed)
    )
    test_pool = build_split(
        args.test_size,
        f_te,
        fl_te,
        te_o,
        te_l,
        args,
        np.random.default_rng(args.seed + 1),
    )

    # Eén gezamenlijk voorgrondlabel voor de paarse variant: direct na de achter-klassen
    fg_label = 11 if args.achter == "fashion" else len(args.klassen) + 1
    # In de Voor-variant bestaan alleen voorste objecten: hernummer die naar 1..K
    voor_offset = 10 if args.achter == "fashion" else 0
    train_pool = [
        (paar, extra_varianten(s, fg_label, args.paars, voor_offset))
        for paar, s in train_pool
    ]
    test_pool = [
        (paar, extra_varianten(s, fg_label, args.paars, voor_offset))
        for paar, s in test_pool
    ]

    for n in sorted(args.sizes):
        for variant, soort in VARIANTEN:
            root = os.path.join(args.out, f"{prefix}{soort}_{n}")
            for sub in ("RGB", "Label", "Depth", "Region", "Rand"):
                os.makedirs(os.path.join(root, sub), exist_ok=True)
            tr_regels, tr_meta = save(
                train_pool[:n], root, 0, "train", variant, fg_label, voor_offset
            )
            te_regels, te_meta = save(
                test_pool, root, n, "test", variant, fg_label, voor_offset
            )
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
                f"{prefix}{soort}_{n}: overlap gemiddeld {ov.mean():.2f} "
                f"(min {ov.min():.2f}, max {ov.max():.2f})"
            )
    K = len(args.klassen)
    if args.achter == "fashion":
        print(f"Met: num_classes = {n_classes} (1..10 kleding, 11..{10 + K} Caltech)")
        print("Zonder/Clean: num_classes = 11 (alleen 1..10 kleding)")
        print(
            f"Voor: num_classes = {K + 1} (Caltech hernummerd naar 1..{K}: {list(args.klassen)})"
        )
    else:
        print(f"Met/Zonder/Clean/Voor: num_classes = {n_classes}")
    print(
        f"Paars: num_classes = {fg_label + 1} (labels 1..{fg_label - 1} achter-klassen, "
        f"{fg_label} = voorgrond)"
    )


if __name__ == "__main__":
    main()
