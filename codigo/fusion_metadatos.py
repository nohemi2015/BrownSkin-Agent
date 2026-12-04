"""BrownSkin-Agent (BSA) - Fase 1: fusión de embeddings con metadatos clínicos.

Pregunta: ¿agregar edad, sexo, zona anatómica y los conceptos MONET mejora la separación
maligno/benigno, sobre todo la ESPECIFICIDAD en piel media y oscura tras recalibrar por tono?

Variantes (todas con regresión logística, misma partición, C elegida por log-loss en validación):
  solo_imagen     embeddings (clínica + dermatoscópica)
  solo_meta       edad, sexo, zona, 7 conceptos MONET x 2 imágenes
  imagen_meta     embeddings + metadatos
  imagen_meta_tono  lo anterior + tono de piel como variable de entrada

Para cada variante se reportan AUROC por grupo de tono y sensibilidad/especificidad con
umbral global y con umbral por tono (fijados con predicciones fuera de pliegue en TRAIN,
como en recalibracion_tono.py). Evaluación en VALIDACIÓN.

No se usa 'image_manipulation': describe cómo se tomó la foto, no la lesión (posible atajo).

Uso:
  python fusion_metadatos.py --feats feats_dinov2.npz --split-csv milk10k_split_por_lesion.csv --out fusion_dinov2
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from recalibracion_tono import MALIGNOS, SEED, TONOS, umbral

warnings.filterwarnings("ignore")
CS = [0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0]


def tabla_metadatos(split_csv, lesion_ids, train_mask):
    d = pd.read_csv(split_csv)
    monet = [c for c in d.columns if c.startswith("MONET_")]
    d["mod"] = np.where(d["image_type"].str.startswith("dermoscopic"), "derm", "clin")
    m = d.pivot(index="lesion_id", columns="mod", values=monet)
    m.columns = [f"{a}_{b}" for a, b in m.columns]
    les = d.drop_duplicates("lesion_id").set_index("lesion_id")
    meta = pd.DataFrame(index=les.index)
    edad_med = les.loc[lesion_ids[train_mask], "age_approx"].median()  # imputación solo con TRAIN
    meta["edad"] = les["age_approx"].fillna(edad_med)
    meta["edad_falta"] = les["age_approx"].isna().astype(float)
    meta["sexo_m"] = (les["sex"] == "male").astype(float)
    meta = meta.join(pd.get_dummies(les["site"].fillna("desconocido"), prefix="zona", dtype=float))
    meta = meta.join(m)
    tono = pd.get_dummies(les["skin_tone_class"], prefix="tono", dtype=float)
    return meta.loc[lesion_ids].to_numpy(), tono.loc[lesion_ids].to_numpy(), list(meta.columns)


def modelo(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def p_mal(clf, X):
    cl = list(clf.classes_)
    return clf.predict_proba(X)[:, [cl.index(c) for c in MALIGNOS if c in cl]].sum(axis=1)


def evaluar(nombre, X, y, ymal, tono, tr, va):
    # C por log-loss en validación
    mejor = None
    for C in CS:
        clf = modelo(C).fit(X[tr], y[tr])
        ll = log_loss(y[va], clf.predict_proba(X[va]), labels=list(clf.classes_))
        if mejor is None or ll < mejor[1]:
            mejor = (C, ll, clf)
    C, ll, clf = mejor
    # Umbrales con predicciones fuera de pliegue en TRAIN
    strat = pd.Series(y[tr]) + "|" + pd.Series(tono[tr])
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    oof = np.zeros(tr.sum())
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X[tr], strat):
        oof[b] = p_mal(modelo(C).fit(X[tr][a], y[tr][a]), X[tr][b])
    yt, tt = ymal[tr], tono[tr]
    u = {"global": {g: umbral(oof, yt, 0.95) for g in TONOS},
         "por_tono": {g: umbral(oof[tt == g], yt[tt == g], 0.95) for g in TONOS}}
    pv, yv, tv = p_mal(clf, X[va]), ymal[va], tono[va]
    filas = []
    for g in ["global"] + TONOS:
        m = np.ones(len(yv), bool) if g == "global" else tv == g
        fila = {"variante": nombre, "C": C, "logloss_val": round(ll, 3), "grupo": g,
                "n": int(m.sum()), "n_malignas": int(yv[m].sum()),
                "AUROC": round(roc_auc_score(yv[m], pv[m]), 3)}
        for est, uu in u.items():
            t = np.array([uu[x] for x in tv])[m]
            f = pv[m] >= t
            fila[f"sens_{est}"] = round(f[yv[m] == 1].mean(), 3)
            fila[f"espec_{est}"] = round(1 - f[yv[m] == 0].mean(), 3)
        filas.append(fila)
    return filas, pv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--out", default="fusion")
    a = ap.parse_args()

    d = np.load(a.feats, allow_pickle=True)
    E, y, split, tono, lid = d["X"], d["dx"].astype(str), d["split"].astype(str), d["tone_group"].astype(str), d["lesion_id"]
    ymal = np.isin(y, MALIGNOS).astype(int)
    tr, va = split == "train", split == "val"
    M, T, cols = tabla_metadatos(a.split_csv, lid, tr)
    print(f"{E.shape[1]} dims de imagen + {M.shape[1]} variables de metadatos: {cols}")

    variantes = {
        "solo_imagen": E,
        "solo_meta": M,
        "imagen_meta": np.hstack([E, M]),
        "imagen_meta_tono": np.hstack([E, M, T]),
    }
    filas, probs = [], {}
    for k, X in variantes.items():
        f, probs[k] = evaluar(k, X, y, ymal, tono, tr, va)
        filas += f
        print(f"  {k}: C = {f[0]['C']}, log-loss val = {f[0]['logloss_val']}")

    # Diferencia de AUROC global (bootstrap pareado) frente a solo_imagen
    yv = ymal[va]
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(yv), len(yv)) for _ in range(2000)]
    dif = {}
    for k in variantes:
        if k == "solo_imagen":
            continue
        ds = [roc_auc_score(yv[i], probs[k][i]) - roc_auc_score(yv[i], probs["solo_imagen"][i]) for i in idx]
        dif[k] = {"dif_AUROC": round(roc_auc_score(yv, probs[k]) - roc_auc_score(yv, probs["solo_imagen"]), 3),
                  "IC95": [round(float(np.percentile(ds, 2.5)), 3), round(float(np.percentile(ds, 97.5)), 3)]}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(filas)
    t.to_csv(out / "fusion_por_tono.csv", index=False)
    (out / "fusion_dif_auroc.json").write_text(json.dumps(dif, indent=2, ensure_ascii=False))
    pd.set_option("display.width", 220)
    print(t.drop(columns=["logloss_val"]).to_string(index=False))
    print("\nAUROC global frente a solo_imagen (IC95 bootstrap pareado):", json.dumps(dif, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
