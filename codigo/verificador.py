"""BrownSkin-Agent (BSA) - Agente verificador, versión fase 1.

Combina en una regla de decisión las piezas evaluadas antes:
  clasificador (DINOv2 + regresión logística), evidencia (vecinos del mismo tono),
  umbral por tono, desacuerdo y novedad. Cada lesión recibe UNA de tres salidas:
    maligno   -> referir (sospecha de malignidad)
    benigno   -> decisión automática benigna
    abstener  -> referir al dermatólogo sin diagnóstico automático

Regla (en este orden):
  1. fuera_de_dominio : similitud con el caso más parecido < percentil 1 de train
  2. maligno          : p_combinada >= umbral del grupo de tono (95 % sens. en train)
  3. desacuerdo       : clasificador y evidencia discrepan (cada uno con su umbral por tono)
  4. zona_gris        : logit(umbral) - logit(p_combinada) < delta del grupo de tono
  5. benigno          : en otro caso

Todos los parámetros (umbrales, percentil de novedad y delta por tono) se fijan con
predicciones FUERA DE PLIEGUE en TRAIN. delta se elige por tono como el menor valor que da
sensibilidad efectiva >= --sens-efectiva (maligno o abstener cuentan como "no se pierde").
Evaluación en VALIDACIÓN.

Salidas:
  verificador_por_tono.csv   punto de operación: cobertura, sensibilidad efectiva, malignas perdidas,
                             benignas resueltas sin referir, motivos de abstención
  riesgo_cobertura.csv       curva al variar delta (mismo delta para todos los tonos)

Uso:
  python verificador.py --feats feats_dinov2.npz --out verificador_dinov2
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from agente_evidencia import IndiceCasos, logit
from fusion_metadatos import modelo, p_mal
from recalibracion_tono import MALIGNOS, SEED, TONOS, umbral

warnings.filterwarnings("ignore")


def piezas(Xref, yref, tref, Xq, tq, C, k):
    """p_clasificador, p_evidencia (vecinos mismo tono), p_combinada y similitud máxima."""
    pc = p_mal(modelo(C).fit(Xref, yref), Xq)
    ind = IndiceCasos(Xref, yref, tref, np.arange(len(yref)))
    pk, smax = [], []
    for x, t in zip(Xq, tq):
        idx, sim = ind.buscar(x, t, k, "tono")
        pk.append(ind.p_knn(idx, sim))
        smax.append(sim.max())
    pk, smax = np.array(pk), np.array(smax)
    pm = 1 / (1 + np.exp(-(logit(pc) + logit(pk)) / 2))
    return {"c": pc, "k": pk, "m": pm, "smax": smax}


def decidir(P, tono, par, delta):
    n = len(tono)
    tc = np.array([par["t_c"][g] for g in tono])
    tk = np.array([par["t_k"][g] for g in tono])
    tm = np.array([par["t_m"][g] for g in tono])
    dl = np.array([delta[g] for g in tono]) if isinstance(delta, dict) else np.full(n, delta)
    salida = np.array(["benigno"] * n, dtype=object)
    motivo = np.array(["-"] * n, dtype=object)
    margen = logit(tm) - logit(P["m"])
    reglas = [
        (P["smax"] < par["sim_min"], "abstener", "fuera_de_dominio"),
        (P["m"] >= tm, "maligno", "p_combinada"),
        ((P["c"] >= tc) != (P["k"] >= tk), "abstener", "desacuerdo"),
        (margen < dl, "abstener", "zona_gris"),
    ]
    libre = np.ones(n, bool)
    for cond, s, mtv in reglas:
        m = libre & cond
        salida[m], motivo[m] = s, mtv
        libre &= ~m
    return salida, motivo


def resumen(salida, motivo, ymal, tono, etiqueta):
    filas = []
    for g in ["global"] + TONOS:
        m = np.ones(len(ymal), bool) if g == "global" else tono == g
        s, y = salida[m], ymal[m]
        filas.append({
            **etiqueta, "grupo": g, "n": int(m.sum()), "n_malignas": int(y.sum()),
            "cobertura_automatica": round(float((s != "abstener").mean()), 3),
            "tasa_abstencion": round(float((s == "abstener").mean()), 3),
            "sens_efectiva": round(float((s[y == 1] != "benigno").mean()), 3),
            "malignas_perdidas": int(((s == "benigno") & (y == 1)).sum()),
            "benignas_resueltas_sin_referir": round(float((s[y == 0] == "benigno").mean()), 3),
            "VPN_benigno": round(float((y[s == "benigno"] == 0).mean()), 3) if (s == "benigno").any() else None,
            "abst_fuera_dominio": int((motivo[m] == "fuera_de_dominio").sum()),
            "abst_desacuerdo": int((motivo[m] == "desacuerdo").sum()),
            "abst_zona_gris": int((motivo[m] == "zona_gris").sum()),
        })
    return filas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--C", type=float, default=0.01)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--sens", type=float, default=0.95, help="sensibilidad objetivo de los umbrales por tono")
    ap.add_argument("--sens-efectiva", type=float, default=0.99, help="objetivo de (maligno + abstener) entre malignas")
    ap.add_argument("--out", default="verificador")
    a = ap.parse_args()

    d = np.load(a.feats, allow_pickle=True)
    X, y, split, tono = d["X"], d["dx"].astype(str), d["split"].astype(str), d["tone_group"].astype(str)
    ymal = np.isin(y, MALIGNOS).astype(int)
    tr, va = split == "train", split == "val"
    Xtr, ytr, ttr, mtr = X[tr], y[tr], tono[tr], ymal[tr]

    # 1) Piezas fuera de pliegue en TRAIN
    strat = pd.Series(ytr) + "|" + pd.Series(ttr)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    O = {k: np.zeros(tr.sum()) for k in ["c", "k", "m", "smax"]}
    for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, strat):
        p = piezas(Xtr[f_tr], ytr[f_tr], ttr[f_tr], Xtr[f_te], ttr[f_te], a.C, a.k)
        for k in O:
            O[k][f_te] = p[k]

    # 2) Parámetros desde TRAIN
    par = {f"t_{k}": {g: umbral(O[k][ttr == g], mtr[ttr == g], a.sens) for g in TONOS} for k in ["c", "k", "m"]}
    par["sim_min"] = float(np.percentile(O["smax"], 1))
    deltas = np.round(np.arange(0, 4.01, 0.1), 2)
    delta = {}
    for g in TONOS:
        m = ttr == g
        for dlt in deltas:
            s, _ = decidir({k: v[m] for k, v in O.items()}, ttr[m], par, dlt)
            if (s[mtr[m] == 1] != "benigno").mean() >= a.sens_efectiva:
                delta[g] = float(dlt)
                break
        else:
            delta[g] = float(deltas[-1])
    print("Umbrales por tono (combinada):", {g: round(v, 3) for g, v in par["t_m"].items()})
    print(f"Similitud mínima (fuera de dominio): {par['sim_min']:.3f}")
    print(f"delta por tono para sensibilidad efectiva >= {a.sens_efectiva:.0%} en train:", delta)

    # 3) VALIDACIÓN
    P = piezas(Xtr, ytr, ttr, X[va], tono[va], a.C, a.k)
    yv, tv = ymal[va], tono[va]
    filas = []
    for nombre, dl, sin_desac in [("sin_abstencion", 0.0, True), ("desacuerdo", 0.0, False), ("verificador_completo", delta, False)]:
        par_v = dict(par)
        if sin_desac:  # solo umbral por tono: sin novedad ni desacuerdo
            par_v = {**par, "sim_min": -1.0, "t_c": {g: 0.0 for g in TONOS}, "t_k": {g: 0.0 for g in TONOS}}
        s, mt = decidir(P, tv, par_v, dl)
        filas += resumen(s, mt, yv, tv, {"configuracion": nombre})
    tabla = pd.DataFrame(filas)

    curva = []
    for dlt in deltas:
        s, mt = decidir(P, tv, par, float(dlt))
        for f in resumen(s, mt, yv, tv, {"delta": float(dlt)}):
            curva.append(f)
    curva = pd.DataFrame(curva)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(out / "verificador_por_tono.csv", index=False)
    curva.to_csv(out / "riesgo_cobertura.csv", index=False)
    (out / "parametros.json").write_text(json.dumps({**par, "delta": delta, "C": a.C, "k": a.k}, indent=2, ensure_ascii=False))
    pd.set_option("display.width", 240)
    cols = ["configuracion", "grupo", "n", "n_malignas", "cobertura_automatica", "sens_efectiva", "malignas_perdidas",
            "benignas_resueltas_sin_referir", "VPN_benigno", "abst_fuera_dominio", "abst_desacuerdo", "abst_zona_gris"]
    print(tabla[cols].to_string(index=False))


if __name__ == "__main__":
    main()
