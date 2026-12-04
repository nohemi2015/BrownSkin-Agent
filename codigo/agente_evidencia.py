"""BrownSkin-Agent (BSA) - Agente de Evidencia, versión fase 1: recuperación de casos similares.

Ante una lesión, busca en TRAIN las lesiones más parecidas (similitud coseno de embeddings)
y devuelve:
  - los casos vecinos con su diagnóstico confirmado (evidencia citable para el informe)
  - p_knn: probabilidad de malignidad según los vecinos (ponderada por similitud)
  - acuerdo con el clasificador: si discrepan, el verificador puede abstenerse y referir

Modos de recuperación:
  global   los k vecinos más cercanos de todo TRAIN
  tono     garantiza al menos m vecinos del MISMO grupo de tono (si existen); el resto, global

Subcomandos:
  evaluar   compara clasificador, kNN y su combinación (AUROC, sensibilidad y especificidad
            con umbral por tono), y la abstención por desacuerdo (riesgo-cobertura). En VALIDACIÓN.
  caso      imprime y guarda la evidencia de una lesión concreta (JSON para el informe).

Uso:
  python agente_evidencia.py evaluar --feats feats_dinov2.npz --split-csv milk10k_split_por_lesion.csv --out evidencia_dinov2
  python agente_evidencia.py caso --feats feats_dinov2.npz --split-csv milk10k_split_por_lesion.csv --lesion IL_5947209
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from recalibracion_tono import MALIGNOS, SEED, TONOS, umbral
from fusion_metadatos import modelo, p_mal

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------- índice de casos
class IndiceCasos:
    def __init__(self, X, dx, tono, lesion_id):
        self.Z = X / np.linalg.norm(X, axis=1, keepdims=True)
        self.dx, self.tono, self.lid = np.asarray(dx), np.asarray(tono), np.asarray(lesion_id)
        self.mal = np.isin(self.dx, MALIGNOS).astype(float)

    def buscar(self, x, tono_q, k=15, modo="global", m_mismo_tono=5):
        z = x / np.linalg.norm(x)
        sim = self.Z @ z
        orden = np.argsort(-sim)
        if modo == "tono":
            mismo = orden[self.tono[orden] == tono_q][:m_mismo_tono]
            resto = [i for i in orden if i not in set(mismo)][: k - len(mismo)]
            idx = np.concatenate([mismo, resto]).astype(int)
        else:
            idx = orden[:k]
        return idx, sim[idx]

    def p_knn(self, idx, sim, tau=0.05):
        w = np.exp((sim - sim.max()) / tau)  # más peso a los más parecidos
        return float((w * self.mal[idx]).sum() / w.sum())


def p_knn_lote(indice, Xq, tq, k, modo):
    return np.array([indice.p_knn(*indice.buscar(x, t, k, modo)) for x, t in zip(Xq, tq)])


# ----------------------------------------------------------------------------- evaluación
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def evaluar(a):
    d = np.load(a.feats, allow_pickle=True)
    X, y, split, tono = d["X"], d["dx"].astype(str), d["split"].astype(str), d["tone_group"].astype(str)
    ymal = np.isin(y, MALIGNOS).astype(int)
    tr, va = split == "train", split == "val"
    Xtr, ytr, ttr, mtr = X[tr], y[tr], tono[tr], ymal[tr]

    # Predicciones fuera de pliegue en TRAIN (para fijar umbrales sin fuga)
    strat = pd.Series(ytr) + "|" + pd.Series(ttr)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, strat))
    oof = {k: np.zeros(tr.sum()) for k in ["clasificador", "knn_global", "knn_tono"]}
    for f_tr, f_te in folds:
        oof["clasificador"][f_te] = p_mal(modelo(a.C).fit(Xtr[f_tr], ytr[f_tr]), Xtr[f_te])
        ind = IndiceCasos(Xtr[f_tr], ytr[f_tr], ttr[f_tr], np.arange(len(f_tr)))
        oof["knn_global"][f_te] = p_knn_lote(ind, Xtr[f_te], ttr[f_te], a.k, "global")
        oof["knn_tono"][f_te] = p_knn_lote(ind, Xtr[f_te], ttr[f_te], a.k, "tono")

    # Modelos finales con todo TRAIN, aplicados a VALIDACIÓN
    ind = IndiceCasos(Xtr, ytr, ttr, d["lesion_id"][tr])
    pv = {"clasificador": p_mal(modelo(a.C).fit(Xtr, ytr), X[va]),
          "knn_global": p_knn_lote(ind, X[va], tono[va], a.k, "global"),
          "knn_tono": p_knn_lote(ind, X[va], tono[va], a.k, "tono")}
    for nombre, kn in [("clasif+knn_global", "knn_global"), ("clasif+knn_tono", "knn_tono")]:
        oof[nombre] = 1 / (1 + np.exp(-(logit(oof["clasificador"]) + logit(oof[kn])) / 2))
        pv[nombre] = 1 / (1 + np.exp(-(logit(pv["clasificador"]) + logit(pv[kn])) / 2))

    yv, tv = ymal[va], tono[va]
    filas = []
    for nombre in pv:
        u = {g: umbral(oof[nombre][ttr == g], mtr[ttr == g], 0.95) for g in TONOS}
        f = pv[nombre] >= np.array([u[g] for g in tv])
        for g in ["global"] + TONOS:
            m = np.ones(len(yv), bool) if g == "global" else tv == g
            filas.append({"fuente": nombre, "grupo": g, "n": int(m.sum()), "n_malignas": int(yv[m].sum()),
                          "AUROC": round(roc_auc_score(yv[m], pv[nombre][m]), 3),
                          "sens_por_tono": round(f[m][yv[m] == 1].mean(), 3),
                          "espec_por_tono": round(1 - f[m][yv[m] == 0].mean(), 3),
                          "malignas_falladas": int(((yv[m] == 1) & ~f[m]).sum())})
    tabla = pd.DataFrame(filas)

    # Abstención por desacuerdo: clasificador vs evidencia (cada uno con su umbral por tono)
    def decide(nombre):
        u = {g: umbral(oof[nombre][ttr == g], mtr[ttr == g], 0.95) for g in TONOS}
        return pv[nombre] >= np.array([u[g] for g in tv])
    dc, dk = decide("clasificador"), decide("knn_tono")
    acuerdo = dc == dk
    absten = []
    for g in ["global"] + TONOS:
        m = np.ones(len(yv), bool) if g == "global" else tv == g
        ma = m & acuerdo
        absten.append({"grupo": g, "n": int(m.sum()),
                       "tasa_desacuerdo_referir": round(1 - acuerdo[m].mean(), 3),
                       "sens_en_aceptados": round(dc[ma][yv[ma] == 1].mean(), 3) if (yv[ma] == 1).any() else None,
                       "espec_en_aceptados": round(1 - dc[ma][yv[ma] == 0].mean(), 3) if (yv[ma] == 0).any() else None,
                       "malignas_no_detectadas_y_no_referidas": int(((yv == 1) & ~dc & acuerdo & m).sum())})
    abst = pd.DataFrame(absten)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(out / "evidencia_por_tono.csv", index=False)
    abst.to_csv(out / "abstencion_por_desacuerdo.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"k = {a.k} vecinos; modo 'tono' garantiza 5 del mismo grupo\n")
    print(tabla.to_string(index=False))
    print("\nAbstención cuando clasificador y evidencia (knn_tono) discrepan:")
    print(abst.to_string(index=False))


# ----------------------------------------------------------------------------- un caso
def caso(a):
    d = np.load(a.feats, allow_pickle=True)
    X, y, split, tono, lid = d["X"], d["dx"].astype(str), d["split"].astype(str), d["tone_group"].astype(str), d["lesion_id"]
    tr = split == "train"
    meta = pd.read_csv(a.split_csv).drop_duplicates("lesion_id").set_index("lesion_id")
    i = int(np.where(lid == a.lesion)[0][0])
    if tr[i]:
        print("AVISO: la lesión está en TRAIN; se excluye a sí misma del índice.")
    usar = tr & (lid != a.lesion)
    ind = IndiceCasos(X[usar], y[usar], tono[usar], lid[usar])
    clf = modelo(a.C).fit(X[usar], y[usar])
    p_clf = float(p_mal(clf, X[i:i + 1])[0])
    idx, sim = ind.buscar(X[i], tono[i], a.k, "tono")
    p_k = ind.p_knn(idx, sim)
    vecinos = [{"lesion_id": str(ind.lid[j]), "similitud": round(float(s), 3), "dx": str(ind.dx[j]),
                "diagnostico": str(meta.loc[ind.lid[j], "diagnosis_full"]),
                "confirmacion": str(meta.loc[ind.lid[j], "diagnosis_confirm_type"]),
                "tono": int(meta.loc[ind.lid[j], "skin_tone_class"]), "zona": str(meta.loc[ind.lid[j], "site"])}
               for j, s in zip(idx, sim)]
    malignos_vec = [v for v in vecinos if v["dx"] in MALIGNOS]
    salida = {
        "lesion_id": a.lesion, "particion": str(split[i]), "tono_grupo": str(tono[i]),
        "p_maligno_clasificador": round(p_clf, 3), "p_maligno_evidencia": round(p_k, 3),
        "vecinos_malignos": f"{len(malignos_vec)} de {len(vecinos)}",
        "vecinos_mismo_tono": sum(v["tono"] in {"oscuro_0-1": (0, 1), "medio_2": (2,), "claro_3-5": (3, 4, 5)}[str(tono[i])] for v in vecinos),
        "vecinos": vecinos,
        "diagnostico_real": str(y[i]) if a.revelar else "(oculto; use --revelar)",
    }
    print(json.dumps(salida, indent=1, ensure_ascii=False))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"evidencia_{a.lesion}.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nombre in ["evaluar", "caso"]:
        s = sub.add_parser(nombre)
        s.add_argument("--feats", required=True)
        s.add_argument("--split-csv", required=True)
        s.add_argument("--C", type=float, default=0.01)
        s.add_argument("--k", type=int, default=15)
        s.add_argument("--out", default="evidencia")
        if nombre == "caso":
            s.add_argument("--lesion", required=True)
            s.add_argument("--revelar", action="store_true", help="muestra el diagnóstico real")
    a = ap.parse_args()
    evaluar(a) if a.cmd == "evaluar" else caso(a)


if __name__ == "__main__":
    main()
