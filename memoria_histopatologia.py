"""Análisis de sensibilidad: memoria de casos restringida a diagnósticos confirmados por histopatología
(respuesta al comentario mayor 4 del revisor).

La memoria congelada de BSA tiene 4,454 lesiones de MILK10K; 187 (4.2 %) se diagnosticaron solo por valoración
clínica ("single contributor clinical assessment"), 4 de ellas malignas. Aquí se repite BSA con la memoria
restringida a las 4,267 lesiones con histopatología. El clasificador, la regla de combinación y el resto no cambian;
los umbrales por tono se vuelven a fijar fuera de pliegue en MILK10K con la memoria restringida (99 %), igual que en
`preparar`, y se aplican sin cambios a los conjuntos externos.

Uso (cmd, desde C:\\proyecto_agentes):
  python codigo\\memoria_histopatologia.py --csv splits\\milk10k_split_por_lesion.csv --paquete modelos\\bsa_dermlip_r.joblib --milk features\\feats_milk_dermlip.npz --ddi features\\feats_ddi_dermlip.npz --fitz features\\feats_fitz_dermlip.npz --midas features\\feats_midas_dermlip.npz --ddi2 features\\feats_ddi2_dermlip.npz --pad features\\feats_pad_dermlip.npz
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from bsa_agente import ACRAL, MALIGNOS, SEED, TONOS, combinar, modelo, umbrales_y_especificidad
from puntos_operacion import NOMBRE, cargar
from validacion_ddi import Indice, p_mal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paquete", required=True)
    ap.add_argument("--milk", required=True)
    for k in NOMBRE:
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--salida", default="salidas")
    a = ap.parse_args()
    P = joblib.load(a.paquete)

    conf = pd.read_csv(a.csv).drop_duplicates("lesion_id").set_index("lesion_id")["diagnosis_confirm_type"]
    histo = conf.astype(str).str.lower().str.contains("histo")

    # ---------------- umbrales fuera de pliegue en MILK10K (mismos pliegues que `preparar`)
    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    dev = np.isin(m["split"].astype(str), ["train", "val"])
    Xd, yd, td = m["X"][dev, :D], m["dx"].astype(str)[dev], m["tone_group"].astype(str)[dev]
    hd = histo.reindex(m["lesion_id"].astype(str)[dev]).fillna(False).to_numpy(bool)
    md = np.isin(yd, MALIGNOS).astype(int)
    strat = pd.Series(yd) + "|" + pd.Series(td)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    oc, oe_t, oe_h = np.zeros(len(yd)), np.zeros(len(yd)), np.zeros(len(yd))
    for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, strat):
        oc[f_te] = p_mal(modelo(P["C"]).fit(Xd[f_tr], yd[f_tr]), Xd[f_te])
        oe_t[f_te] = Indice(Xd[f_tr], md[f_tr], td[f_tr]).p(Xd[f_te], td[f_te])
        h = f_tr[hd[f_tr]]  # memoria del pliegue solo con histopatología
        oe_h[f_te] = Indice(Xd[h], md[h], td[h]).p(Xd[f_te], td[f_te])
    U = {"completa": umbrales_y_especificidad(combinar(oc, oe_t, P["regla"]), md, td, P["sens"])[0],
         "histopatologia": umbrales_y_especificidad(combinar(oc, oe_h, P["regla"]), md, td, P["sens"])[0]}
    print("Comprobación: umbrales con memoria completa = paquete:",
          all(abs(U["completa"][g] - P["umbrales"][g]) < 1e-9 for g in TONOS))
    print("Umbrales con memoria de histopatología: " + ", ".join(f"{g} {v:.3f}" for g, v in U["histopatologia"].items()))

    hm = histo.reindex(pd.Index(P["lesion"]).astype(str)).fillna(False).to_numpy(bool)
    ymem = np.isin(P["dx"], MALIGNOS).astype(int)
    print(f"Memoria completa: {len(hm)} lesiones; con histopatología: {hm.sum()} "
          f"(se quitan {(~hm).sum()}, {int(ymem[~hm].sum())} malignas)")
    IND = {"completa": Indice(P["X"], ymem, P["tono"]), "histopatologia": Indice(P["X"][hm], ymem[hm], P["tono"][hm])}

    filas = []
    for k in NOMBRE:
        if not getattr(a, k):
            continue
        X, y, tono, fot, pac, sitio = cargar(k, getattr(a, k))
        pc = p_mal(P["clf"], X)
        acral = np.array([bool(s) and any(w in s.lower() for w in ACRAL) for s in sitio])
        for mem, ind in IND.items():
            s = combinar(pc, ind.p(X, tono), P["regla"])
            r = (s >= np.array([U[mem][t] for t in tono])) | acral
            for f in ["todos", "V-VI"]:
                g = np.ones(len(y), bool) if f == "todos" else fot == f
                yy, rr, ss = y[g], r[g], s[g]
                if not g.any():
                    continue
                filas.append({"conjunto": NOMBRE[k], "memoria": mem, "fototipo": f, "imagenes": int(g.sum()),
                              "malignas": int(yy.sum()), "malignas_perdidas": int(((yy == 1) & ~rr).sum()),
                              "sensibilidad": round(float(rr[yy == 1].mean()), 3) if yy.sum() else None,
                              "especificidad": round(float(1 - rr[yy == 0].mean()), 3) if (yy == 0).any() else None,
                              "refiere": round(float(rr.mean()), 3),
                              "AUROC": round(roc_auc_score(yy, ss), 3) if 0 < yy.sum() < len(yy) else None})
    t = pd.DataFrame(filas)
    out = Path(a.salida) / "memoria_histopatologia"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "memoria_histopatologia.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n" + t.to_string(index=False))
    print(f"\nGuardado {out / 'memoria_histopatologia.csv'}")


if __name__ == "__main__":
    main()
