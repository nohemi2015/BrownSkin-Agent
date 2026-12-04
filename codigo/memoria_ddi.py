"""BrownSkin-Agent (BSA) - ¿Puede el agente de Evidencia adaptarse a una población nueva
agregando casos confirmados a su memoria, SIN reentrenar el clasificador?

Escenario: un hospital suma a la memoria de BSA sus propios casos con diagnóstico confirmado.
Se simula con DDI mediante validación cruzada estratificada (fototipo x malignidad),
5 pliegues repetida --repeticiones veces: cada imagen de DDI se evalúa con una memoria que
contiene las OTRAS imágenes de DDI, nunca a sí misma.

Configuraciones de memoria del agente de Evidencia:
  milk          solo MILK10k (como en validacion_ddi.py)
  milk+ddi      MILK10k + casos DDI de los otros pliegues
  milk+ddi_V-VI MILK10k + solo los casos DDI V-VI de los otros pliegues
  solo_ddi      solo casos DDI de los otros pliegues (memoria local)

Para cada una: AUROC de la evidencia sola y de la combinada (clasificador entrenado SOLO con MILK10k),
por fototipo, en "todas" y "comparables". Además, especificidad a 95 % de sensibilidad con umbral
fijado en los pliegues de entrenamiento de DDI, por fototipo.

Limitación: DDI no trae identificador de paciente; si un paciente tiene varias fotos, podrían
caer en pliegues distintos y la memoria vería un caso casi idéntico (estimación optimista).

Uso:
  python memoria_ddi.py --milk feats_dinov2.npz --ddi feats_ddi_dinov2.npz --out memoria_ddi
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from validacion_ddi import (BENIGNAS_COMPARABLES, FST, MALIGNAS_COMPARABLES, MALIGNOS, Indice, logit, modelo,
                            p_mal, umbral)

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--milk", required=True)
    ap.add_argument("--ddi", required=True)
    ap.add_argument("--C", type=float, default=0.03, help="la C que eligió validacion_ddi.py")
    ap.add_argument("--repeticiones", type=int, default=5)
    ap.add_argument("--out", default="memoria_ddi")
    a = ap.parse_args()

    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    X, y, split, tono = m["X"][:, :D], m["dx"].astype(str), m["split"].astype(str), m["tone_group"].astype(str)
    dev = (split == "train") | (split == "val")
    Xm, ym, tm = X[dev], np.isin(y[dev], MALIGNOS).astype(int), tono[dev]

    e = np.load(a.ddi, allow_pickle=True)
    Xe, ye, fst, dis = e["X"], e["malignant"].astype(int), e["fst"].astype(int), e["disease"].astype(str)
    te = np.array([FST[f][1] for f in fst])
    comparable = np.array([(ye[i] == 1 and dis[i].startswith(MALIGNAS_COMPARABLES)) or
                           (ye[i] == 0 and dis[i] in BENIGNAS_COMPARABLES) for i in range(len(ye))])

    p_clf = p_mal(modelo(a.C).fit(Xm, y[dev]), Xe)  # clasificador fijo: solo MILK10k
    print(f"Clasificador entrenado solo con MILK10k (C = {a.C}); memoria variable.")

    configs = ["milk", "milk+ddi", "milk+ddi_V-VI", "solo_ddi"]
    estr = pd.Series(fst.astype(str)) + "|" + pd.Series(ye.astype(str))
    resultados = []
    for rep in range(a.repeticiones):
        P = {c: np.zeros(len(ye)) for c in configs}
        U = {c: np.zeros(len(ye)) for c in configs}  # umbral por fototipo fijado en pliegues de entrenamiento
        for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=rep).split(Xe, estr):
            mem = {
                "milk": (Xm, ym, tm),
                "milk+ddi": (np.vstack([Xm, Xe[f_tr]]), np.r_[ym, ye[f_tr]], np.r_[tm, te[f_tr]]),
                "milk+ddi_V-VI": (np.vstack([Xm, Xe[f_tr][fst[f_tr] == 56]]), np.r_[ym, ye[f_tr][fst[f_tr] == 56]],
                                  np.r_[tm, te[f_tr][fst[f_tr] == 56]]),
                "solo_ddi": (Xe[f_tr], ye[f_tr], te[f_tr]),
            }
            for c, (Xi, yi, ti) in mem.items():
                ind = Indice(Xi, yi, ti)
                P[c][f_te] = ind.p(Xe[f_te], te[f_te])
                # umbral: evidencia de los pliegues de entrenamiento, con memoria sin ellos mismos (otra CV interna)
                p_in = np.zeros(len(f_tr))
                for a_tr, a_te in StratifiedKFold(4, shuffle=True, random_state=rep).split(f_tr, estr.iloc[f_tr]):
                    base = {"milk": (Xm, ym, tm),
                            "milk+ddi": (np.vstack([Xm, Xe[f_tr][a_tr]]), np.r_[ym, ye[f_tr][a_tr]], np.r_[tm, te[f_tr][a_tr]]),
                            "milk+ddi_V-VI": (np.vstack([Xm, Xe[f_tr][a_tr][fst[f_tr][a_tr] == 56]]),
                                              np.r_[ym, ye[f_tr][a_tr][fst[f_tr][a_tr] == 56]],
                                              np.r_[tm, te[f_tr][a_tr][fst[f_tr][a_tr] == 56]]),
                            "solo_ddi": (Xe[f_tr][a_tr], ye[f_tr][a_tr], te[f_tr][a_tr])}[c]
                    pk = Indice(*base).p(Xe[f_tr][a_te], te[f_tr][a_te])
                    p_in[a_te] = 1 / (1 + np.exp(-(logit(p_clf[f_tr][a_te]) + logit(pk)) / 2))
                for f in (12, 34, 56):
                    k = fst[f_tr] == f
                    U[c][f_te[fst[f_te] == f]] = umbral(p_in[k], ye[f_tr][k], 0.95)
        for c in configs:
            pm = 1 / (1 + np.exp(-(logit(p_clf) + logit(P[c])) / 2))
            for analisis, sel in [("todas", np.ones(len(ye), bool)), ("comparables", comparable)]:
                for f in [None, 12, 34, 56]:
                    mm = sel & (np.ones(len(ye), bool) if f is None else fst == f)
                    yy = ye[mm]
                    flag = pm[mm] >= U[c][mm]
                    resultados.append({
                        "repeticion": rep, "memoria": c, "analisis": analisis,
                        "fototipo": "todos" if f is None else FST[f][0], "n": int(mm.sum()), "n_malignas": int(yy.sum()),
                        "AUROC_clasificador": roc_auc_score(yy, p_clf[mm]),
                        "AUROC_evidencia": roc_auc_score(yy, P[c][mm]),
                        "AUROC_combinada": roc_auc_score(yy, pm[mm]),
                        "sens_95": flag[yy == 1].mean(), "espec_95": 1 - flag[yy == 0].mean()})
        print(f"  repetición {rep + 1}/{a.repeticiones} lista")

    r = pd.DataFrame(resultados)
    claves = ["memoria", "analisis", "fototipo", "n", "n_malignas"]
    met = ["AUROC_clasificador", "AUROC_evidencia", "AUROC_combinada", "sens_95", "espec_95"]
    resumen = r.groupby(claves, sort=False)[met].agg(["mean", "std"])
    resumen.columns = [f"{x}_{s}" for x, s in resumen.columns]
    resumen = resumen.reset_index()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "memoria_ddi_repeticiones.csv", index=False)
    resumen.round(3).to_csv(out / "memoria_ddi_resumen.csv", index=False)
    pd.set_option("display.width", 250)
    cols = claves + [f"{x}_mean" for x in met]
    print("\nPromedio de", a.repeticiones, "repeticiones:")
    print(resumen[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
