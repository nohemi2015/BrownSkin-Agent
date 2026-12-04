"""BrownSkin-Agent (BSA) - ¿El desacuerdo entre imagen CLÍNICA y DERMATOSCÓPICA es una buena señal de abstención?

Motivo: en verificador.py, abstenerse por desacuerdo clasificador-vs-evidencia no superó a un umbral
más bajo, porque ambas fuentes ya estaban dentro de la probabilidad combinada. Aquí la señal es nueva:
dos clasificadores, uno por modalidad, que miran la lesión por separado.

Estrategias (todas calibradas en TRAIN con predicciones fuera de pliegue, objetivo de
sensibilidad efectiva >= --sens-efectiva por grupo de tono; evaluadas en VALIDACIÓN):
  umbral_solo      p_combinada (clasificador + evidencia) >= umbral por tono
  umbral+modalidad maligno si p_combinada >= umbral; abstener si clínica y dermatoscopía discrepan;
                   el umbral se sube lo más posible manteniendo el objetivo

Si la señal aporta información, umbral+modalidad debe resolver MÁS benignas sin referir con la
misma sensibilidad efectiva.

Uso:
  python desacuerdo_modalidad.py --feats feats_dinov2.npz --out modalidad_dinov2
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from fusion_metadatos import modelo, p_mal
from recalibracion_tono import MALIGNOS, SEED, TONOS, umbral
from verificador import piezas

warnings.filterwarnings("ignore")


def todas(Xref, yref, tref, Xq, tq, C, k, D):
    p = piezas(Xref, yref, tref, Xq, tq, C, k)
    p["clin"] = p_mal(modelo(C).fit(Xref[:, :D], yref), Xq[:, :D])
    p["derm"] = p_mal(modelo(C).fit(Xref[:, D:], yref), Xq[:, D:])
    return p


def politica(p, tono, t_m, t_cl, t_de, usar_modalidad):
    tm = np.array([t_m[g] for g in tono])
    mal = p["m"] >= tm
    abst = np.zeros(len(tono), bool)
    if usar_modalidad:
        dc = p["clin"] >= np.array([t_cl[g] for g in tono])
        dd = p["derm"] >= np.array([t_de[g] for g in tono])
        abst = ~mal & (dc != dd)
    return mal, abst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--C", type=float, default=0.01)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--sens-efectiva", type=float, default=0.99)
    ap.add_argument("--out", default="modalidad")
    a = ap.parse_args()

    d = np.load(a.feats, allow_pickle=True)
    X, y, split, tono = d["X"], d["dx"].astype(str), d["split"].astype(str), d["tone_group"].astype(str)
    D = X.shape[1] // 2  # [clínica | dermatoscópica]
    ymal = np.isin(y, MALIGNOS).astype(int)
    tr, va = split == "train", split == "val"
    Xtr, ytr, ttr, mtr = X[tr], y[tr], tono[tr], ymal[tr]

    strat = pd.Series(ytr) + "|" + pd.Series(ttr)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    O = {k: np.zeros(tr.sum()) for k in ["c", "k", "m", "smax", "clin", "derm"]}
    for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, strat):
        p = todas(Xtr[f_tr], ytr[f_tr], ttr[f_tr], Xtr[f_te], ttr[f_te], a.C, a.k, D)
        for k in O:
            O[k][f_te] = p[k]

    t_cl = {g: umbral(O["clin"][ttr == g], mtr[ttr == g], 0.95) for g in TONOS}
    t_de = {g: umbral(O["derm"][ttr == g], mtr[ttr == g], 0.95) for g in TONOS}

    # Umbral por tono: el MÁS ALTO que mantiene sensibilidad efectiva >= objetivo en train
    def calibrar(usar_mod):
        t = {}
        for g in TONOS:
            m = ttr == g
            cand = np.sort(np.unique(O["m"][m]))[::-1]
            elegido = cand[-1]
            for c in cand:
                mal, ab = politica({k: v[m] for k, v in O.items()}, ttr[m], {g: c}, t_cl, t_de, usar_mod)
                if (mal | ab)[mtr[m] == 1].mean() >= a.sens_efectiva:
                    elegido = c
                    break
            t[g] = float(elegido)
        return t

    P = todas(Xtr, ytr, ttr, X[va], tono[va], a.C, a.k, D)
    yv, tv = ymal[va], tono[va]
    filas = []
    for nombre, usar in [("umbral_solo", False), ("umbral+modalidad", True)]:
        t_m = calibrar(usar)
        mal, ab = politica(P, tv, t_m, t_cl, t_de, usar)
        ben = ~mal & ~ab
        for g in ["global"] + TONOS:
            m = np.ones(len(yv), bool) if g == "global" else tv == g
            filas.append({"estrategia": nombre, "grupo": g, "n": int(m.sum()), "n_malignas": int(yv[m].sum()),
                          "umbral": round(t_m[g], 3) if g != "global" else None,
                          "sens_efectiva": round(float((~ben[m])[yv[m] == 1].mean()), 3),
                          "malignas_perdidas": int((ben & m & (yv == 1)).sum()),
                          "benignas_resueltas_sin_referir": round(float(ben[m][yv[m] == 0].mean()), 3),
                          "abstenciones_por_modalidad": int((ab & m).sum())})

    # ¿Es informativa la señal? Malignidad entre casos con y sin desacuerdo clínica/dermatoscopía
    dc = P["clin"] >= np.array([t_cl[g] for g in tv])
    dd = P["derm"] >= np.array([t_de[g] for g in tv])
    des = dc != dd
    info = pd.DataFrame([{"grupo": g,
                          "pct_desacuerdo": round(float(des[tv == g].mean()), 3),
                          "malignas_si_desacuerdo": round(float(yv[(tv == g) & des].mean()), 3) if ((tv == g) & des).any() else None,
                          "malignas_si_acuerdo": round(float(yv[(tv == g) & ~des].mean()), 3)} for g in TONOS])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(filas)
    t.to_csv(out / "modalidad_vs_umbral.csv", index=False)
    info.to_csv(out / "informatividad_desacuerdo.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.to_string(index=False))
    print("\nProporción de malignas según haya o no desacuerdo clínica/dermatoscopía (validación):")
    print(info.to_string(index=False))


if __name__ == "__main__":
    main()
