"""Reajuste de BSA consciente de duplicados (respuesta al comentario mayor 1 de la segunda revisión).

La auditoría encontró fotos clínicas idénticas bajo dos identificadores de lesión, repartidas entre
entrenamiento y validación de MILK10K. Este script:

  1. Busca de forma determinista los grupos de duplicados y casi-duplicados del desarrollo (train + val):
     pares con similitud coseno >= --umbral-grupo (0.95 por omisión) en los embeddings clínicos, unidos en
     grupos (unión-búsqueda). Lista los identificadores exactos y el pliegue que tenían.
  2. Auditoría de influencia sobre el sistema congelado: rehace exactamente los pliegues de `preparar` y
     dice qué lesión fija cada umbral por tono y si pertenece a un grupo de duplicados.
  3. Reajuste corregido (post hoc): pliegues por GRUPO (StratifiedGroupKFold), de modo que todo el grupo cae
     en el mismo pliegue y queda fuera, completo, del ajuste del clasificador y de la memoria de su consulta;
     de cada grupo de copias exactas (>= 0.999) se conserva una sola lesión. Se reajustan el clasificador
     (con su estandarización, dentro de cada pliegue), la elección de regla y los umbrales por tono.
  4. Compara el sistema congelado original con el corregido: umbrales, regla y resultados en cada conjunto
     externo (perdidas, sensibilidad, especificidad, referencia, AUROC; todos y V-VI).

Los resultados del sistema corregido en conjuntos ya examinados son POST HOC; los del congelado siguen siendo
los resultados principales del artículo. Nada se sobrescribe: el paquete corregido se guarda aparte.

Uso (cmd, desde C:\\proyecto_agentes):
  python codigo\\reajuste_duplicados.py --milk features\\feats_milk_dermlip.npz --paquete modelos\\bsa_dermlip_r.joblib --ddi features\\feats_ddi_dermlip.npz --fitz features\\feats_fitz_dermlip.npz --midas features\\feats_midas_dermlip.npz --ddi2 features\\feats_ddi2_dermlip.npz --pad features\\feats_pad_dermlip.npz
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from bsa_agente import ACRAL, MALIGNOS, REGLAS, SEED, TONOS, combinar, modelo, umbrales_y_especificidad
from puntos_operacion import NOMBRE, cargar
from validacion_ddi import Indice, p_mal


def grupos_por_similitud(X, corte):
    """Une en grupos las lesiones con similitud coseno >= corte (unión-búsqueda). Devuelve id de grupo y pares."""
    Z = X / np.linalg.norm(X, axis=1, keepdims=True)
    padre = np.arange(len(X))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    pares = []
    for i0 in range(0, len(X), 1024):
        S = Z[i0:i0 + 1024] @ Z.T
        for a, b in zip(*np.where(S >= corte)):
            i, j = i0 + a, b
            if i < j:
                pares.append((i, j, float(S[a, b])))
                padre[raiz(i)] = raiz(j)
    return np.array([raiz(i) for i in range(len(X))]), pares


def oof(Xd, yd, td, md, C, pliegues):
    oc, oe, pl = np.zeros(len(yd)), np.zeros(len(yd)), np.zeros(len(yd), int)
    for k, (f_tr, f_te) in enumerate(pliegues):
        oc[f_te] = p_mal(modelo(C).fit(Xd[f_tr], yd[f_tr]), Xd[f_te])
        oe[f_te] = Indice(Xd[f_tr], md[f_tr], td[f_tr]).p(Xd[f_te], td[f_te])
        pl[f_te] = k + 1
    return oc, oe, pl


def elegir_regla(oc, oe, md, td, sens):
    tabla = {}
    for r in REGLAS:
        u, esp = umbrales_y_especificidad(combinar(oc, oe, r), md, td, sens)
        tabla[r] = (min(esp.values()), float(np.mean(list(esp.values()))), u)
    return max(tabla, key=lambda r: (tabla[r][0], tabla[r][1])), tabla


def evaluar(P, X, y, tono, fot, sitio):
    ind = Indice(P["X"], np.isin(P["dx"], MALIGNOS).astype(int), P["tono"])
    s = combinar(p_mal(P["clf"], X), ind.p(X, tono), P["regla"])
    acral = np.array([bool(v) and any(w in v.lower() for w in ACRAL) for v in sitio])
    r = (s >= np.array([P["umbrales"][t] for t in tono])) | acral
    filas = []
    for f in ["todos", "V-VI"]:
        g = np.ones(len(y), bool) if f == "todos" else fot == f
        yy, rr, ss = y[g], r[g], s[g]
        if not g.any():
            continue
        filas.append({"fototipo": f, "imagenes": int(g.sum()), "malignas": int(yy.sum()),
                      "perdidas": int(((yy == 1) & ~rr).sum()),
                      "sensibilidad": round(float(rr[yy == 1].mean()), 3) if yy.sum() else None,
                      "especificidad": round(float(1 - rr[yy == 0].mean()), 3) if (yy == 0).any() else None,
                      "refiere": round(float(rr.mean()), 3),
                      "AUROC": round(roc_auc_score(yy, ss), 3) if 0 < yy.sum() < len(yy) else None})
    return filas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--milk", required=True)
    ap.add_argument("--paquete", required=True)
    for k in NOMBRE:
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--umbral-grupo", type=float, default=0.95, help="similitud para agrupar casi-duplicados")
    ap.add_argument("--umbral-copia", type=float, default=0.999, help="similitud para considerar copia exacta")
    ap.add_argument("--salida", default="salidas")
    a = ap.parse_args()
    out = Path(a.salida) / "duplicados"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    P = joblib.load(a.paquete)
    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    dev = np.isin(m["split"].astype(str), ["train", "val"])
    Xd, yd = m["X"][dev, :D], m["dx"].astype(str)[dev]
    td, ld, sd = m["tone_group"].astype(str)[dev], m["lesion_id"].astype(str)[dev], m["split"].astype(str)[dev]
    md = np.isin(yd, MALIGNOS).astype(int)
    strat = pd.Series(yd) + "|" + pd.Series(td)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    strat = strat.to_numpy()

    # ---------------------------------------------------------------- 1. grupos deterministas
    grupo, pares = grupos_por_similitud(Xd, a.umbral_grupo)
    pl_orig = np.zeros(len(yd), int)
    for k, (_, f_te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, strat)):
        pl_orig[f_te] = k + 1
    tab_pares = pd.DataFrame([{"lesion_1": ld[i], "lesion_2": ld[j], "similitud": round(s, 4),
                               "tipo": "copia exacta" if s >= a.umbral_copia else "casi-duplicado",
                               "particion_1": sd[i], "particion_2": sd[j], "dx_1": yd[i], "dx_2": yd[j],
                               "tono_1": td[i], "tono_2": td[j],
                               "pliegue_original_1": pl_orig[i], "pliegue_original_2": pl_orig[j],
                               "mismo_pliegue_original": bool(pl_orig[i] == pl_orig[j])} for i, j, s in pares])
    tab_pares.to_csv(out / "pares_duplicados.csv", index=False)
    print(f"Pares con similitud >= {a.umbral_grupo} en el desarrollo: {len(pares)}")
    if len(tab_pares):
        print(tab_pares.to_string(index=False))
    en_grupo = pd.Series(grupo).map(pd.Series(grupo).value_counts()).to_numpy() > 1
    tam = pd.Series(grupo).value_counts()
    print(f"Grupos con más de una lesión: {int((tam > 1).sum())}; lesiones en ellos: {int(tam[tam > 1].sum())}; "
          f"grupo más grande: {int(tam.max())} lesiones")
    if tam.max() > 20:
        print("  Aviso: hay grupos muy grandes; con estos embeddings el corte de similitud es bajo. "
              "Prueba --umbral-grupo 0.98.")

    # ---------------------------------------------------------------- 2. influencia en el sistema congelado
    oc, oe, _ = oof(Xd, yd, td, md, P["C"], StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, strat))
    s0 = combinar(oc, oe, P["regla"])
    u0, _ = umbrales_y_especificidad(s0, md, td, P["sens"])
    print("\nComprobación: umbrales rehechos = paquete congelado:",
          all(abs(u0[g] - P["umbrales"][g]) < 1e-9 for g in TONOS))
    infl = []
    for g in TONOS + ["desconocido"]:
        sel = (md == 1) & ((td == g) if g != "desconocido" else True)
        i = np.where(sel)[0][np.argmin(np.abs(s0[sel] - u0[g]))]
        infl.append({"tono": g, "malignas_oof": int(sel.sum()), "paso_de_sensibilidad": round(1 / sel.sum(), 4),
                     "umbral": round(u0[g], 6), "lesion_que_fija_el_umbral": ld[i],
                     "esa_lesion_esta_en_un_grupo_duplicado": bool(en_grupo[i]),
                     "malignas_en_grupos_duplicados": int((sel & en_grupo).sum())})
    infl = pd.DataFrame(infl)
    print("\nInfluencia de los duplicados en los umbrales congelados:")
    print(infl.to_string(index=False))
    infl.to_csv(out / "influencia_umbrales.csv", index=False)

    # ---------------------------------------------------------------- 3. reajuste corregido
    # conservar una sola lesión por grupo de copias exactas
    grupo_copia, _ = grupos_por_similitud(Xd, a.umbral_copia)
    conservar = ~pd.Series(grupo_copia).duplicated().to_numpy()
    print(f"\nLesiones quitadas por ser copia exacta de otra: {int((~conservar).sum())} "
          f"({', '.join(ld[~conservar])})")
    Xc, yc, tc, lc, mc, gc, stc = (v[conservar] for v in (Xd, yd, td, ld, md, grupo, strat))
    sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    oc1, oe1, pl1 = oof(Xc, yc, tc, mc, P["C"], sgkf.split(Xc, stc, gc))
    assert all(len(set(pl1[gc == g])) == 1 for g in np.unique(gc)), "un grupo quedó en dos pliegues"
    regla1, tabla1 = elegir_regla(oc1, oe1, mc, tc, P["sens"])
    u1 = tabla1[regla1][2]
    P1 = dict(P)
    P1.update({"clf": modelo(P["C"]).fit(Xc, yc), "X": Xc, "dx": yc, "tono": tc, "lesion": lc,
               "regla": regla1, "umbrales": u1, "nota": "reajuste post hoc consciente de duplicados"})
    joblib.dump(P1, Path(a.paquete).with_name(Path(a.paquete).stem + "_sin_duplicados.joblib"))

    comp = pd.DataFrame([{"tono": g, "umbral_congelado": round(P["umbrales"][g], 6), "umbral_corregido": round(u1[g], 6),
                          "diferencia": round(u1[g] - P["umbrales"][g], 6)} for g in TONOS + ["desconocido"]])
    print(f"\nRegla elegida: congelado '{P['regla']}', corregido '{regla1}'")
    print(comp.to_string(index=False))
    comp.to_csv(out / "umbrales_comparados.csv", index=False)
    pd.DataFrame({"lesion_id": lc, "pliegue_por_grupo": pl1, "grupo": gc}).to_csv(out / "pliegues_por_grupo.csv", index=False)

    # ---------------------------------------------------------------- 4. resultados externos
    filas = []
    for k in NOMBRE:
        if not getattr(a, k):
            continue
        X, y, tono, fot, pac, sitio = cargar(k, getattr(a, k))
        for nombre_p, PP in [("congelado", P), ("corregido (post hoc)", P1)]:
            for f in evaluar(PP, X, y, tono, fot, sitio):
                filas.append({"conjunto": NOMBRE[k], "sistema": nombre_p, **f})
    t = pd.DataFrame(filas)
    t.to_csv(out / "resultados_comparados.csv", index=False)
    print("\n" + t.to_string(index=False))
    print(f"\nTodo en {out}")


if __name__ == "__main__":
    main()
