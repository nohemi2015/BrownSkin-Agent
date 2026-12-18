"""Separa el efecto de los duplicados del efecto del azar en los pliegues, y mide la estabilidad de los umbrales
(seguimiento del comentario mayor 1 y del punto sobre los saltos de 1/32 del comentario mayor 2).

En el reajuste con pliegues por grupo cambió el umbral del tono oscuro (0.171 -> 0.236), aunque ningún duplicado
es de tono oscuro. El umbral oscuro es la puntuación MÁS BAJA de las 32 malignas oscuras fuera de pliegue, así que
depende de cómo caen esas pocas lesiones en los pliegues. Este script separa las dos causas:

  A. Cambio mínimo: se conservan los pliegues ORIGINALES de `preparar` y solo se mueve cada lesión duplicada al
     pliegue de su pareja (y se quita una de cada copia exacta). Si los umbrales casi no cambian, el efecto de los
     duplicados es despreciable.
  B. Estabilidad por semilla: se repite la asignación de pliegues con 50 semillas distintas (el sistema y los datos
     son los mismos; el clasificador final y la memoria NO cambian, solo los umbrales fuera de pliegue) y se aplica
     cada juego de umbrales a los conjuntos externos. Da la distribución de umbrales, de cánceres perdidos y de tasa
     de referencia, y dónde cae el sistema congelado (semilla 42) dentro de ella.

Uso (cmd, desde C:\\proyecto_agentes; tarda unos minutos por semilla en CPU, ~15-30 min en total):
  python codigo\\estabilidad_umbrales.py --milk features\\feats_milk_dermlip.npz --paquete modelos\\bsa_dermlip_r.joblib --pares salidas\\duplicados\\pares_duplicados.csv --ddi features\\feats_ddi_dermlip.npz --fitz features\\feats_fitz_dermlip.npz --midas features\\feats_midas_dermlip.npz --ddi2 features\\feats_ddi2_dermlip.npz --pad features\\feats_pad_dermlip.npz
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from bsa_agente import ACRAL, MALIGNOS, SEED, TONOS, combinar, modelo, umbrales_y_especificidad
from puntos_operacion import NOMBRE, cargar
from validacion_ddi import Indice, p_mal


def oof_por_pliegue(Xd, yd, td, md, C, pliegue):
    oc, oe = np.zeros(len(yd)), np.zeros(len(yd))
    for k in np.unique(pliegue):
        te, tr = pliegue == k, pliegue != k
        oc[te] = p_mal(modelo(C).fit(Xd[tr], yd[tr]), Xd[te])
        oe[te] = Indice(Xd[tr], md[tr], td[tr]).p(Xd[te], td[te])
    return oc, oe


def pliegues_semilla(Xd, strat, semilla):
    pl = np.zeros(len(Xd), int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=semilla).split(Xd, strat)):
        pl[te] = k + 1
    return pl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--milk", required=True)
    ap.add_argument("--paquete", required=True)
    ap.add_argument("--pares", required=True, help="salidas\\duplicados\\pares_duplicados.csv")
    for k in NOMBRE:
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--semillas", type=int, default=50)
    ap.add_argument("--salida", default="salidas")
    a = ap.parse_args()
    out = Path(a.salida) / "estabilidad"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    P = joblib.load(a.paquete)
    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    dev = np.isin(m["split"].astype(str), ["train", "val"])
    Xd, yd = m["X"][dev, :D], m["dx"].astype(str)[dev]
    td, ld = m["tone_group"].astype(str)[dev], m["lesion_id"].astype(str)[dev]
    md = np.isin(yd, MALIGNOS).astype(int)
    strat = pd.Series(yd) + "|" + pd.Series(td)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    strat = strat.to_numpy()
    sens = P["sens"]

    # puntuaciones externas con el clasificador y la memoria congelados (no cambian entre semillas)
    ind = Indice(P["X"], np.isin(P["dx"], MALIGNOS).astype(int), P["tono"])
    ext = {}
    for k in NOMBRE:
        if getattr(a, k):
            X, y, tono, fot, pac, sitio = cargar(k, getattr(a, k))
            acral = np.array([bool(s) and any(w in s.lower() for w in ACRAL) for s in sitio])
            ext[NOMBRE[k]] = (combinar(p_mal(P["clf"], X), ind.p(X, tono), P["regla"]), y, tono, fot, acral)
            print(f"{NOMBRE[k]}: puntuaciones listas")

    def aplicar(u):
        fila = {}
        for n, (s, y, tono, fot, acral) in ext.items():
            r = (s >= np.array([u[t] for t in tono])) | acral
            fila[f"{n}_perdidas"] = int(((y == 1) & ~r).sum())
            fila[f"{n}_refiere"] = round(float(r.mean()), 4)
            vv = fot == "V-VI"
            if (y[vv] == 1).any():
                fila[f"{n}_perdidas_V-VI"] = int(((y == 1) & ~r & vv).sum())
        return fila

    # ---------------------------------------------------------------- A. cambio mínimo
    pares = pd.read_csv(a.pares)
    pl0 = pliegues_semilla(Xd, strat, SEED)
    pos = {l: i for i, l in enumerate(ld)}
    pl_min = pl0.copy()
    quitar = np.zeros(len(ld), bool)
    for _, f in pares.iterrows():
        i, j = pos[f["lesion_1"]], pos[f["lesion_2"]]
        pl_min[j] = pl_min[i]  # la pareja va al pliegue de la primera
        if f["tipo"] == "copia exacta":
            quitar[j] = True
    keep = ~quitar
    oc, oe = oof_por_pliegue(Xd[keep], yd[keep], td[keep], md[keep], P["C"], pl_min[keep])
    u_min, _ = umbrales_y_especificidad(combinar(oc, oe, P["regla"]), md[keep], td[keep], sens)
    filas = [{"analisis": "congelado (semilla 42)", **{f"umbral_{g}": round(P["umbrales"][g], 6) for g in TONOS + ["desconocido"]},
              **aplicar(P["umbrales"])},
             {"analisis": "A. cambio mínimo: duplicados en el mismo pliegue, sin copias",
              **{f"umbral_{g}": round(u_min[g], 6) for g in TONOS + ["desconocido"]}, **aplicar(u_min)}]
    print("\nA. Cambio mínimo (pliegues originales; solo se mueven los duplicados):")
    print(pd.DataFrame(filas).T.to_string(header=False))

    # ---------------------------------------------------------------- B. estabilidad por semilla
    sem = []
    for s in range(a.semillas):
        oc, oe = oof_por_pliegue(Xd, yd, td, md, P["C"], pliegues_semilla(Xd, strat, 1000 + s))
        sc = combinar(oc, oe, P["regla"])
        u, _ = umbrales_y_especificidad(sc, md, td, sens)
        osc = (td == TONOS[0]) & (md == 1)
        lid_osc = ld[osc][np.argmin(sc[osc])]
        sem.append({"semilla": 1000 + s, **{f"umbral_{g}": round(u[g], 6) for g in TONOS + ["desconocido"]},
                    "lesion_que_fija_umbral_oscuro": lid_osc, **aplicar(u)})
        print(f"  semilla {s + 1}/{a.semillas}: umbral oscuro {u[TONOS[0]]:.3f}")
    sem = pd.DataFrame(sem)
    sem.to_csv(out / "umbrales_por_semilla.csv", index=False)
    num = sem.drop(columns=["semilla", "lesion_que_fija_umbral_oscuro"])
    resumen = num.describe(percentiles=[0.05, 0.5, 0.95]).T[["min", "5%", "50%", "95%", "max"]]
    resumen["congelado"] = pd.Series(filas[0])
    resumen["percentil_del_congelado"] = [round(float((num[c] < filas[0][c]).mean() * 100), 1) if c in filas[0] else None
                                          for c in num.columns]
    print(f"\nB. Distribución con {a.semillas} asignaciones de pliegues (clasificador y memoria fijos):")
    print(resumen.to_string())
    print("\nLesión que fija el umbral oscuro (frecuencia):")
    print(sem["lesion_que_fija_umbral_oscuro"].value_counts().to_string())
    resumen.to_csv(out / "resumen_estabilidad.csv")
    pd.DataFrame(filas).to_csv(out / "cambio_minimo.csv", index=False)
    print(f"\nTodo en {out}")


if __name__ == "__main__":
    main()
