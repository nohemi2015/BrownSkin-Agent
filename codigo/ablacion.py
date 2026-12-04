"""Ablación de BrownSkin-Agent: se quita una pieza a la vez y se recalculan los umbrales en MILK10k.

Cada variante usa el MISMO clasificador y la MISMA memoria del paquete congelado. Sus umbrales se fijan, igual
que en BSA, con predicciones fuera de pliegue de MILK10k (99% de sensibilidad) y luego se aplican sin cambios.
Variantes:
  completo              clasificador + evidencia del mismo tono, regla "maximo", umbral por tono, regla acral
  sin_evidencia         solo el clasificador, umbral por tono
  solo_evidencia        solo los casos parecidos (mismo tono), umbral por tono
  evidencia_sin_tono    clasificador + evidencia SIN exigir casos del mismo tono, "maximo", umbral por tono
  umbral_global         como completo, pero un solo umbral para todos los tonos
  regla_logit_media     como completo, pero combinando con el promedio de logits (fase 1)
  sin_regla_acral       como completo, sin referir siempre los sitios acrales (solo cambia en MIDAS)

Uso (cmd, desde C:\\proyecto_agentes):
  python codigo\\ablacion.py --paquete modelos\\bsa_dermlip_r.joblib --milk features\\feats_milk_dermlip.npz --ddi features\\feats_ddi_dermlip.npz --fitz features\\feats_fitz_dermlip.npz --midas features\\feats_midas_dermlip.npz
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from bsa_agente import ACRAL, MALIGNOS, SEED, TONOS, cargar_conjunto, combinar, modelo, umbrales_y_especificidad
from validacion_ddi import Indice, p_mal, umbral

VARIANTES = ["completo", "sin_evidencia", "solo_evidencia", "evidencia_sin_tono", "umbral_global",
             "regla_logit_media", "sin_regla_acral"]


def puntaje(v, pc, pe, pa):
    """Puntaje de cada variante a partir de clasificador (pc), evidencia del mismo tono (pe) y sin tono (pa)."""
    if v == "sin_evidencia":
        return pc
    if v == "solo_evidencia":
        return pe
    if v == "evidencia_sin_tono":
        return combinar(pc, pa, "maximo")
    if v == "regla_logit_media":
        return combinar(pc, pe, "logit_media")
    return combinar(pc, pe, "maximo")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paquete", required=True)
    ap.add_argument("--milk", required=True)
    ap.add_argument("--ddi", default=None)
    ap.add_argument("--fitz", default=None)
    ap.add_argument("--midas", default=None)
    ap.add_argument("--salida", default="salidas")
    a = ap.parse_args()

    P = joblib.load(a.paquete)
    sens = P["sens"]
    # ---------------- predicciones fuera de pliegue en MILK10k (mismos pliegues que `preparar`)
    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    dev = np.isin(m["split"].astype(str), ["train", "val"])
    Xd, yd, td = m["X"][dev, :D], m["dx"].astype(str)[dev], m["tone_group"].astype(str)[dev]
    md = np.isin(yd, MALIGNOS).astype(int)
    strat = pd.Series(yd) + "|" + pd.Series(td)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    oc, oe, oa = np.zeros(len(yd)), np.zeros(len(yd)), np.zeros(len(yd))
    for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, strat):
        oc[f_te] = p_mal(modelo(P["C"]).fit(Xd[f_tr], yd[f_tr]), Xd[f_te])
        ind = Indice(Xd[f_tr], md[f_tr], td[f_tr])
        oe[f_te] = ind.p(Xd[f_te], td[f_te])
        oa[f_te] = ind.p(Xd[f_te], np.array(["desconocido"] * len(f_te)))
    umbrales = {}
    for v in VARIANTES:
        s = puntaje(v, oc, oe, oa)
        u, _ = umbrales_y_especificidad(s, md, td, sens)
        if v == "umbral_global":
            g = umbral(s, md, sens)
            u = {k: g for k in u}
        umbrales[v] = u
    print("Comprobación: umbrales de 'completo' = paquete:",
          all(abs(umbrales["completo"][g] - P["umbrales"][g]) < 1e-9 for g in TONOS))

    # ---------------- conjuntos externos
    conjuntos = {}
    for nombre in ("ddi", "fitz"):
        if getattr(a, nombre):
            X, y, tono, fot, dx, archivo, comp = cargar_conjunto(nombre, getattr(a, nombre))
            conjuntos[nombre] = (X, y, tono, fot, np.array([""] * len(y)))
    if a.midas:
        e = np.load(a.midas, allow_pickle=True)
        sel = (e["midas_distance"].astype(str) == "6in") & (e["maligna"].astype(int) >= 0)
        conjuntos["midas_6in"] = (e["X"][sel], e["maligna"].astype(int)[sel], e["tono"].astype(str)[sel],
                                  e["fototipo"].astype(str)[sel], e["sitio"].astype(str)[sel])

    ind = Indice(P["X"], np.isin(P["dx"], MALIGNOS).astype(int), P["tono"])
    filas = []
    for nombre, (X, y, tono, fot, sitio) in conjuntos.items():
        print(f"\n{nombre}: {len(y)} imágenes, {y.sum()} malignas")
        pc = p_mal(P["clf"], X)
        pe = ind.p(X, tono)
        pa = ind.p(X, np.array(["desconocido"] * len(y)))
        acral = np.array([bool(s) and any(w in s.lower() for w in ACRAL) for s in sitio])
        for v in VARIANTES:
            s = puntaje(v, pc, pe, pa)
            r = s >= np.array([umbrales[v][t] for t in tono])
            if v != "sin_regla_acral":
                r = r | acral
            for f in ["todos", "V-VI"]:
                k = np.ones(len(y), bool) if f == "todos" else fot == f
                yy, rr, ss = y[k], r[k], s[k]
                filas.append({"conjunto": nombre, "variante": v, "fototipo": f, "imagenes": int(k.sum()),
                              "malignas": int(yy.sum()),
                              "sensibilidad": round(float(rr[yy == 1].mean()), 3) if yy.sum() else None,
                              "especificidad": round(float(1 - rr[yy == 0].mean()), 3) if (yy == 0).any() else None,
                              "refiere": round(float(rr.mean()), 3) if k.any() else None,
                              "malignas_perdidas": int(((yy == 1) & ~rr).sum()),
                              "AUROC": round(roc_auc_score(yy, ss), 3) if 0 < yy.sum() < len(yy) else None})
    t = pd.DataFrame(filas)
    out = Path(a.salida) / "ablacion"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "ablacion.csv", index=False)
    pd.set_option("display.width", 250)
    for (c, f), d in t.groupby(["conjunto", "fototipo"], sort=False):
        print(f"\n== {c} · {f}")
        print(d.drop(columns=["conjunto", "fototipo"]).to_string(index=False))
    print(f"\nGuardado {out / 'ablacion.csv'}")


if __name__ == "__main__":
    main()
