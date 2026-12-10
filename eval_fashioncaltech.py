"""Evalueer alle FashionCaltech-checkpoints (Clean/Met/Zonder/Voor/Paars) in één keer.

Verschil met eval_ckpts.py:
  - zet per checkpoint NUM_CLASSES (de varianten hebben 11, 12 of 21 klassen), zodat je config
    het juiste model bouwt. num_classes komt uit de tabel hieronder; staat de dataset er niet
    in, dan wordt het afgeleid uit het checkpoint zelf (aantal uitgangskanalen).
  - extra metrieken zonder lege klassen:
      alles_acc      goed/totaal over alle gelabelde pixels (zelfde soort getal als behind/infront)
      macc_aanwezig  gemiddelde klasse-accuracy alleen over klassen die in de testset voorkomen
      miou_aanwezig  idem voor IoU
    (macc/miou zoals tijdens trainen blijven er ook in, ter vergelijking.)

Uitvoer (zelfde formaat als eval_ckpts.py, dus plot_samenvatting.py en plot_paren_verschil.py werken):
  <uit>/per_beeld/<ckptnaam>.csv
  <uit>/samenvatting.csv

Gebruik (repo-root, in de container, met GPU):
  apptainer exec --nv --home "$MY" ./container.sif python eval_fashioncaltech.py
  apptainer exec --nv --home "$MY" ./container.sif python eval_fashioncaltech.py \\
      "checkpoints/FashionCaltechVoorOcc_512_*.pth" --uit eval_caltech
  Aparte testset:  --dataset_prefix test_seed100/
"""

import argparse
import csv
import glob
import importlib
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.getcwd())
from models.builder import EncoderDecoder as segmodel  # noqa: E402
from utils.dataloader.dataloader import get_val_loader  # noqa: E402
from utils.dataloader.RGBXDataset import RGBXDataset  # noqa: E402
from utils.val_mm import evaluate  # noqa: E402

NUM_CLASSES = {
    "FashionCaltechCleanOcc": 11,
    "FashionCaltechMetOcc": 21,
    "FashionCaltechZonderOcc": 11,
    "FashionCaltechPaarsOcc": 12,
    "FashionCaltechVoorOcc": 11,
}


class GeenEngine:
    """Minimale vervanger van Engine voor evaluatie op 1 GPU."""
    distributed = False
    local_rank = 0
    world_size = 1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="*", default=["checkpoints/FashionCaltech*.pth"],
                   help="checkpoints of glob-patronen (default: checkpoints/FashionCaltech*.pth)")
    p.add_argument("--config", default="local_configs.DeStijl.DFormerv2_S")
    p.add_argument("--uit", default="eval_fashioncaltech")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--dataset_prefix", default="",
                   help="submap onder datasets/ met een aparte testset, bv. test_seed100/")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    return p.parse_args()


def num_classes_voor(dataset, state_dict):
    basis = dataset.rsplit("_", 1)[0]  # FashionCaltechMetOcc_512 -> FashionCaltechMetOcc
    if basis in NUM_CLASSES:
        return NUM_CLASSES[basis]
    # Afleiden uit de laatste classificatielaag (conv met kleinste aantal uitgangskanalen)
    kandidaten = [v.shape[0] for k, v in state_dict.items()
                  if k.endswith("weight") and v.ndim == 4 and ("seg" in k or "cls" in k)]
    if not kandidaten:
        raise RuntimeError(f"num_classes onbekend voor {dataset}; voeg toe aan NUM_CLASSES")
    return min(kandidaten)


def laad_config(module_naam, dataset, mask, n_classes):
    os.environ["DATASET"] = dataset
    os.environ["DS_SIZE"] = os.path.basename(dataset).rsplit("_", 1)[-1]
    os.environ["NUM_CLASSES"] = str(n_classes)
    for naam in list(sys.modules):  # alle config-modules opnieuw inlezen
        if naam == "local_configs" or naam.startswith("local_configs."):
            del sys.modules[naam]
    config = importlib.import_module(module_naam).C
    config.mask = mask
    config.augmentaties = False
    config.pad = False
    if dataset not in str(config.dataset_path):
        raise RuntimeError(f"config leest DATASET niet: dataset_path={config.dataset_path}")
    if config.num_classes != n_classes:
        raise RuntimeError(f"config leest NUM_CLASSES niet: {config.num_classes} != {n_classes}")
    return config


def metrieken_aanwezig(metric):
    """macc/miou alleen over klassen die in de grondwaarheid voorkomen (geen lege klassen)."""
    hist = metric.hist
    aanwezig = hist.sum(1) > 0
    acc = hist.diag() / hist.sum(1)
    iou = hist.diag() / (hist.sum(0) + hist.sum(1) - hist.diag())
    return (round(acc[aanwezig].mean().item() * 100, 2),
            round(iou[aanwezig].mean().item() * 100, 2),
            int(aanwezig.sum().item()))


def main():
    args = parse_args()
    paden = sorted({p for patroon in args.ckpts for p in glob.glob(patroon)})
    if not paden:
        raise SystemExit(f"geen checkpoints gevonden voor {args.ckpts}")
    print(f"{len(paden)} checkpoints")

    os.makedirs(os.path.join(args.uit, "per_beeld"), exist_ok=True)
    device = torch.device("cuda")
    engine = GeenEngine()

    samen_pad = os.path.join(args.uit, "samenvatting.csv")
    velden = ["ckpt", "dataset", "mask", "seed", "epoch", "num_classes", "klassen_aanwezig",
              "alles_acc", "macc_aanwezig", "miou_aanwezig", "macc", "miou",
              "behind_acc", "infront_acc", "border_acc"]
    nieuw = not os.path.exists(samen_pad)
    mislukt = []

    for pad in paden:
        naam = os.path.splitext(os.path.basename(pad))[0]
        try:
            ck = torch.load(pad, map_location="cpu")
            dataset, mask, seed, epoch = ck["dataset"], ck["mask"], ck["seed"], ck["epoch"]
            n_classes = num_classes_voor(dataset, ck["model"])
            print(f"== {naam}: {dataset} mask={mask} seed={seed} epoch={epoch} num_classes={n_classes}")

            config = laad_config(args.config, args.dataset_prefix + dataset, mask, n_classes)
            print(f"   testset: {config.dataset_path}")
            criterion = nn.CrossEntropyLoss(reduction="none", ignore_index=config.background)
            model = segmodel(cfg=config, criterion=criterion, norm_layer=nn.BatchNorm2d, syncbn=False)
            model.load_state_dict(ck["model"])
            model.to(device).eval()

            val_loader, _ = get_val_loader(engine, RGBXDataset, config, val_batch_size=args.batch_size)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                                 enabled=args.amp):
                metric = evaluate(model, val_loader, config, device, engine, sliding=False)
        except Exception as e:  # één kapot checkpoint mag de rest niet tegenhouden
            print(f"   MISLUKT: {type(e).__name__}: {e}")
            mislukt.append(naam)
            continue

        _, macc = metric.compute_pixel_acc()
        _, miou = metric.compute_iou()
        macc_a, miou_a, n_aanwezig = metrieken_aanwezig(metric)
        rij = {
            "ckpt": naam, "dataset": dataset, "mask": mask, "seed": seed, "epoch": epoch,
            "num_classes": n_classes, "klassen_aanwezig": n_aanwezig,
            "alles_acc": metric.compute_overall_acc(),
            "macc_aanwezig": macc_a, "miou_aanwezig": miou_a,
            "macc": macc, "miou": miou,
            "behind_acc": metric.behind.compute_overall_acc(),
            "infront_acc": metric.infront.compute_overall_acc(),
            "border_acc": metric.border.compute_overall_acc(),
        }
        print("   ", {k: rij[k] for k in ("alles_acc", "macc_aanwezig", "miou_aanwezig",
                                         "behind_acc", "infront_acc", "border_acc")})

        if hasattr(metric, "per_beeld"):
            with open(os.path.join(args.uit, "per_beeld", f"{naam}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["epoch", "fn", "regio", "goed", "totaal"])
                w.writeheader()
                for r in metric.per_beeld:
                    w.writerow({"epoch": epoch, **r})
        else:
            print("   (geen per_beeld in evaluate: per-beeld-CSV overgeslagen)")

        with open(samen_pad, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=velden)
            if nieuw:
                w.writeheader()
                nieuw = False
            w.writerow(rij)

        del model
        torch.cuda.empty_cache()

    print(f"klaar: {samen_pad}")
    if mislukt:
        print(f"mislukt ({len(mislukt)}): {', '.join(mislukt)}")


if __name__ == "__main__":
    main()