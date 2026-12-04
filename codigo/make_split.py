"""Partición por lesión de MILK10k (entrenamiento) para el proyecto BrownSkin-Agent (BSA).

- Cada lesión tiene 2 imágenes (clínica close-up + dermatoscópica); ambas van siempre a la misma partición.
- Estratifica por diagnóstico y grupo de tono de piel, para que los tonos oscuros aparezcan en train, val y test.
- skin_tone_class en MILK10k: 0 = muy oscuro ... 5 = muy claro (no es la escala de Fitzpatrick).

Uso:
    python make_split.py --gt MILK10k_Training_GroundTruth.csv \
        --meta MILK10k_Training_Metadata.csv \
        --supp MILK10k_Training_Supplement.csv --out splits
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TONE_GROUP = {0: "oscuro_0-1", 1: "oscuro_0-1", 2: "medio_2", 3: "claro_3-5", 4: "claro_3-5", 5: "claro_3-5"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--supp", required=True)
    ap.add_argument("--out", default="splits")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    a = ap.parse_args()

    gt = pd.read_csv(a.gt)
    classes = [c for c in gt.columns if c != "lesion_id"]
    assert (gt[classes].sum(axis=1) == 1).all(), "cada lesión debe tener un solo diagnóstico"
    gt["dx"] = gt[classes].idxmax(axis=1)

    meta = pd.read_csv(a.meta)
    supp = pd.read_csv(a.supp)

    # Una fila por lesión para partir
    les = meta.drop_duplicates("lesion_id")[["lesion_id", "skin_tone_class"]].merge(gt[["lesion_id", "dx"]], on="lesion_id")
    assert meta.groupby("lesion_id")["skin_tone_class"].nunique().max() == 1
    les["tone_group"] = les["skin_tone_class"].map(TONE_GROUP)

    # Estrato = diagnóstico + grupo de tono; combinaciones con < 7 lesiones se agrupan solo por diagnóstico,
    # y diagnósticos con < 7 lesiones en total se agrupan como 'raro'
    les["strat"] = les["dx"] + "|" + les["tone_group"]
    small = les["strat"].map(les["strat"].value_counts()) < 7
    les.loc[small, "strat"] = les.loc[small, "dx"]
    small = les["strat"].map(les["strat"].value_counts()) < 7
    les.loc[small, "strat"] = "raro"

    trainval, test = train_test_split(les, test_size=a.test, stratify=les["strat"], random_state=SEED)
    val_frac = a.val / (1 - a.test)
    small = trainval["strat"].map(trainval["strat"].value_counts()) < 2
    trainval.loc[small, "strat"] = "raro"
    train, val = train_test_split(trainval, test_size=val_frac, stratify=trainval["strat"], random_state=SEED)

    split = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    assert split["lesion_id"].is_unique

    # Tabla a nivel imagen
    img = (meta.merge(split[["lesion_id", "dx", "tone_group", "split"]], on="lesion_id")
               .merge(supp, on="isic_id", how="left"))
    assert img.groupby("lesion_id")["split"].nunique().max() == 1, "fuga: una lesión en dos particiones"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    img.to_csv(out / "milk10k_split_por_lesion.csv", index=False)
    for s in ["train", "val", "test"]:
        img[img.split == s].to_csv(out / f"{s}.csv", index=False)

    # Resumen
    print(split["split"].value_counts().to_string(), "\n")
    print(pd.crosstab(split["dx"], split["split"], margins=True).to_string(), "\n")
    print(pd.crosstab(split["skin_tone_class"], split["split"], margins=True).to_string())


if __name__ == "__main__":
    main()
