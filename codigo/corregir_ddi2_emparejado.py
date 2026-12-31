"""Recalcula la especificidad a sensibilidad emparejada de DDI-2 (Tabla S10) con la posición del umbral redondeada
al entero exacto. En puntos_operacion.py, floor((1-0.986)*71) daba 0 por coma flotante (0.99999...) y la meta quedaba
en 71/71. Usa las mismas remuestras (semilla 42, por paciente) que puntos_operacion.py; con --original reproduce
los valores publicados antes de la corrección.

Uso (cmd, desde C:\\proyecto_agentes):
  python codigo\\corregir_ddi2_emparejado.py salidas\\verificacion_emparejado\\puntajes_por_lesion.csv
  python codigo\\corregir_ddi2_emparejado.py salidas\\verificacion_emparejado\\puntajes_por_lesion.csv --original
"""
import math
import sys

import numpy as np
import pandas as pd

SISTEMAS = ["BSA", "Clasificador", "Evidencia", "Zero-shot"]
EXACTA = "--original" not in sys.argv


def umbral(s, y, sens):
    m = np.sort(s[y == 1])
    v = (1 - sens) * len(m)
    j = math.floor(round(v, 9)) if EXACTA else int(np.floor(v))
    return m[min(j, len(m) - 1)]


def tasas(y, r):
    return r[y == 1].mean(), 1 - r[y == 0].mean(), r.mean()


def remuestras(g, n, seed=42):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(g, return_inverse=True)
    mi = [np.where(inv == k)[0] for k in range(inv.max() + 1)]
    for _ in range(n):
        yield np.concatenate([mi[k] for k in rng.integers(0, len(mi), len(mi))])


def ic(v):
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


D = pd.read_csv(sys.argv[1], dtype={"unidad": str})
d = D[D["conjunto"] == "DDI-2"]
y = d["y"].to_numpy(int)
S = {k: d["puntaje_" + k].to_numpy(float) for k in SISTEMAS}
dec = d["decision_bsa_congelada"].to_numpy(bool)
meta = dec[y == 1].mean()
B = {k: [] for k in SISTEMAS}
for sel in remuestras(d["unidad"].to_numpy(str), 2000):
    yb = y[sel]
    if 0 < yb.sum() < len(yb):
        for k in SISTEMAS:
            sb = S[k][sel]
            B[k].append(tasas(yb, sb >= umbral(sb, yb, meta))[1])
print(f"DDI-2, meta de sensibilidad {meta:.3f}, posición {'exacta' if EXACTA else 'en coma flotante (original)'}")
e0 = tasas(y, S["BSA"] >= umbral(S["BSA"], y, meta))[1]
for k in SISTEMAS:
    se, es, rf = tasas(y, S[k] >= umbral(S[k], y, meta))
    lo, hi = ic(B[k])
    t = f"{k:12s} sensibilidad {se:.3f}  especificidad {es:.3f} ({lo:.3f}, {hi:.3f})"
    if k != "BSA":
        dl, dh = ic(np.array(B[k]) - np.array(B["BSA"]))
        t += f"  dif. vs BSA {es - e0:.3f} ({dl:.3f}, {dh:.3f})"
    print(t)
