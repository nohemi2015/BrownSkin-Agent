"""Armonización de etiquetas diagnósticas (tercera revisión, pendiente 1).

En MILK10K la clase AKIEC junta queratosis actínica y carcinoma escamoso in situ (enfermedad de Bowen). BSA trata
toda la clase AKIEC como no maligna, mientras que DDI, MRA-MIDAS y DDI-2 cuentan el carcinoma escamoso in situ
como maligno. Además, FITZPATRICK17K etiqueta la queratosis actínica como maligna, a diferencia de los demás
conjuntos. Este script mide el efecto de armonizar ambas cosas. Todo es POST HOC; el sistema congelado sigue
siendo el resultado principal y no se sobrescribe nada.

  A. Solo umbrales: puntuaciones fuera de pliegue del sistema congelado, pero las lesiones de Bowen cuentan como
     malignas al fijar el umbral de 99 % por tono.
  B. Reajuste armonizado completo (la regla se vuelve a elegir): las lesiones de Bowen pasan a una clase propia, SCCIS, que se suma a las
     clases malignas; se reajustan el clasificador (con su estandarización, dentro de cada pliegue), la memoria,
     la elección de regla y los umbrales. Se usan los MISMOS pliegues que el sistema congelado (comparación
     pareada: solo cambian las etiquetas).
  C. Igual que B, pero con la regla del sistema congelado: así solo cambian las etiquetas.
  FITZPATRICK17K se reporta además con la queratosis actínica como no maligna.

Uso (cmd, desde C:\\proyecto_agentes; lesiones_bowen_milk10k.csv junto a los scripts, en codigo\\):
  python codigo\\armonizacion_bowen.py --milk features\\feats_milk_dermlip.npz --paquete modelos\\bsa_dermlip_r.joblib --bowen codigo\\lesiones_bowen_milk10k.csv --ddi features\\feats_ddi_dermlip.npz --fitz features\\feats_fitz_dermlip.npz --midas features\\feats_midas_dermlip.npz --ddi2 features\\feats_ddi2_dermlip.npz --pad features\\feats_pad_dermlip.npz
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from bsa_agente import ACRAL, MALIGNOS, REGLAS, SEED, TONOS, cargar_conjunto, combinar, modelo, \
    umbrales_y_especificidad
from puntos_operacion import NOMBRE, cargar
from validacion_ddi import Indice

MAL2 = list(MALIGNOS) + ["SCCIS"]


def p_mal(clf, X, malignos):
    cl = list(clf.classes_)
    return clf.predict_proba(X)[:, [cl.index(c) for c in malignos if c in cl]].sum(axis=1)


def oof(Xd, yd, td, md, C, pliegues, malignos):
    oc, oe = np.zeros(len(yd)), np.zeros(len(yd))
    for f_tr, f_te in pliegues:
        oc[f_te] = p_mal(modelo(C).fit(Xd[f_tr], yd[f_tr]), Xd[f_te], malignos)
        oe[f_te] = Indice(Xd[f_tr], md[f_tr], td[f_tr]).p(Xd[f_te], td[f_te])
    return oc, oe


def elegir_regla(oc, oe, md, td, sens):
    tabla = {}
    for r in REGLAS:
        u, esp = umbrales_y_especificidad(combinar(oc, oe, r), md, td, sens)
        tabla[r] = (min(esp.values()), float(np.mean(list(esp.values()))), u)
    return max(tabla, key=lambda r: (tabla[r][0], tabla[r][1])), tabla


def puntuar(P, X, tono, malignos):
    ind = Indice(P["X"], np.isin(P["dx"], malignos).astype(int), P["tono"])
    return combinar(p_mal(P["clf"], X, malignos), ind.p(X, tono), P["regla"])


def resumen(s, umbrales, y, tono, fot, sitio, extra=None):
    acral = np.array([bool(v) and any(w in v.lower() for w in ACRAL) for v in sitio])
    r = (s >= np.array([umbrales[t] for t in tono])) | acral
    filas = []
    grupos = [("todos", np.ones(len(y), bool)), ("V-VI", fot == "V-VI")]
    if extra is not None:
        grupos.append(extra)
    for f, g in grupos:
        if not g.any():
            continue
        yy, rr, ss = y[g], r[g], s[g]
        filas.append({"subgrupo": f, "imagenes": int(g.sum()), "malignas": int(yy.sum()),
                      "perdidas": int(((yy == 1) & ~rr).sum()),
                      "sensibilidad": round(float(rr[yy == 1].mean()), 4) if yy.sum() else None,
                      "especificidad": round(float(1 - rr[yy == 0].mean()), 4) if (yy == 0).any() else None,
                      "refiere": round(float(rr.mean()), 4),
                      "AUROC": round(roc_auc_score(yy, ss), 3) if 0 < yy.sum() < len(yy) else None})
    return filas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--milk", required=True)
    ap.add_argument("--paquete", required=True)
    ap.add_argument("--bowen", required=True, help="CSV con la columna lesion_id de las lesiones de Bowen")
    for k in NOMBRE:
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--salida", default="salidas")
    a = ap.parse_args()
    out = Path(a.salida) / "armonizacion"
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
    pliegues = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, strat))

    bowen = np.isin(ld, pd.read_csv(a.bowen)["lesion_id"].astype(str))
    print(f"Lesiones de Bowen en la memoria (train + val): {int(bowen.sum())}; "
          f"todas en AKIEC: {bool((yd[bowen] == 'AKIEC').all())}")
    print(pd.crosstab(td[bowen], "Bowen").to_string())
    yd2 = np.where(bowen, "SCCIS", yd)
    md2 = np.isin(yd2, MAL2).astype(int)

    # ---------------------------------------------------------------- A. solo umbrales
    oc, oe = oof(Xd, yd, td, md, P["C"], pliegues, MALIGNOS)
    s0 = combinar(oc, oe, P["regla"])
    u0, _ = umbrales_y_especificidad(s0, md, td, P["sens"])
    print("\nComprobación: umbrales rehechos = paquete congelado:",
          all(abs(u0[g] - P["umbrales"][g]) < 1e-9 for g in TONOS))
    uA, _ = umbrales_y_especificidad(s0, md2, td, P["sens"])

    # ---------------------------------------------------------------- B. reajuste armonizado completo
    oc2, oe2 = oof(Xd, yd2, td, md2, P["C"], pliegues, MAL2)
    regla2, tabla2 = elegir_regla(oc2, oe2, md2, td, P["sens"])
    uB = tabla2[regla2][2]
    sB_oof = combinar(oc2, oe2, regla2)
    uC = tabla2[P["regla"]][2]          # C: mismo reajuste, pero con la regla del congelado (aísla las etiquetas)
    print("\nRegla elegida por variante (especificidad mínima entre tonos, media):")
    for r, v in tabla2.items():
        print(f"  {r}: {v[0]:.4f}, {v[1]:.4f}")
    P3 = None
    P2 = dict(P)
    P2.update({"clf": modelo(P["C"]).fit(Xd, yd2), "X": Xd, "dx": yd2, "tono": td, "lesion": ld,
               "regla": regla2, "umbrales": uB, "malignos": MAL2,
               "nota": "reajuste post hoc con carcinoma escamoso in situ (Bowen) como maligno"})
    joblib.dump(P2, Path(a.paquete).with_name(Path(a.paquete).stem + "_armonizado.joblib"))
    P3 = dict(P2)
    P3.update({"regla": P["regla"], "umbrales": uC})

    comp = pd.DataFrame([{"tono": g,
                          "malignas_congelado": int(md[td == g].sum()) if g in TONOS else int(md.sum()),
                          "malignas_armonizado": int(md2[td == g].sum()) if g in TONOS else int(md2.sum()),
                          "umbral_congelado": round(P["umbrales"][g], 6), "umbral_A_solo_umbrales": round(uA[g], 6),
                          "umbral_B_reajuste": round(uB[g], 6),
                          "umbral_C_reajuste_regla_fija": round(uC[g], 6)} for g in TONOS + ["desconocido"]])
    print(f"\nRegla: congelado '{P['regla']}', reajuste armonizado '{regla2}'")
    print(comp.to_string(index=False))
    comp.to_csv(out / "umbrales_armonizados.csv", index=False)

    refB = sB_oof >= np.array([uB[t] for t in td])
    ref0 = s0 >= np.array([P["umbrales"][t] for t in td])
    print(f"\nBowen referidas fuera de pliegue: congelado {int(ref0[bowen].sum())}/{int(bowen.sum())}, "
          f"reajuste armonizado {int(refB[bowen].sum())}/{int(bowen.sum())}")

    # ---------------------------------------------------------------- resultados externos
    filas = []
    for k in NOMBRE:
        if not getattr(a, k):
            continue
        X, y, tono, fot, pac, sitio = cargar(k, getattr(a, k))
        extra, extra_dx = None, None
        if k in ("ddi", "fitz"):
            dx = cargar_conjunto(k, getattr(a, k))[4].astype(str)
            if k == "ddi":
                extra = ("carcinoma escamoso in situ", np.char.lower(dx) == "squamous-cell-carcinoma-in-situ")
            else:
                extra_dx = np.char.lower(dx) == "actinic keratosis"
        s_cong = puntuar(P, X, tono, MALIGNOS)
        s_B = puntuar(P2, X, tono, MAL2)
        s_C = puntuar(P3, X, tono, MAL2)
        variantes = [("congelado", s_cong, P["umbrales"]), ("A solo umbrales (post hoc)", s_cong, uA),
                     ("B reajuste armonizado (post hoc)", s_B, uB),
                     (f"C reajuste armonizado, regla {P['regla']} (post hoc)", s_C, uC)]
        for nombre_v, s, u in variantes:
            for f in resumen(s, u, y, tono, fot, sitio, extra):
                filas.append({"conjunto": NOMBRE[k], "variante": nombre_v, "etiquetas": "originales", **f})
            if extra_dx is not None:   # FITZPATRICK17K con queratosis actínica como no maligna
                y2 = np.where(extra_dx, 0, y)
                for f in resumen(s, u, y2, tono, fot, sitio):
                    filas.append({"conjunto": NOMBRE[k], "variante": nombre_v,
                                  "etiquetas": "queratosis actínica no maligna", **f})
    t = pd.DataFrame(filas)
    t.to_csv(out / "resultados_armonizados.csv", index=False)
    print("\n" + t.to_string(index=False))
    print(f"\nTodo en {out}")


if __name__ == "__main__":
    main()
