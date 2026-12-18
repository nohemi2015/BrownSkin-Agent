"""Incertidumbre de la sensibilidad con datos agrupados por paciente y con cero fallos
(respuesta al comentario mayor 4 de la segunda revisión).

Para BSA y el zero-shot, en cada conjunto externo y fototipo, reporta:
  - unidad de análisis: imágenes, lesiones y pacientes, y pacientes con al menos una lesión maligna;
  - sensibilidad por lesión con IC exacto de Clopper-Pearson (supone lesiones independientes);
  - IC por bootstrap de pacientes (2,000 remuestras), marcado como DEGENERADO cuando no hubo fallos,
    porque remuestrear casos sin fallos no puede producir un fallo;
  - IC exacto ajustado por agrupamiento: Clopper-Pearson con el tamaño efectivo de Kish
    (n_ef = n / efecto de diseño, estimado con la varianza del bootstrap de pacientes). Con cero fallos
    el efecto de diseño no se puede estimar con los datos, y se usa n_ef = pacientes con lesión maligna,
    que equivale a suponer dependencia completa dentro de cada paciente (cota conservadora);
  - IC exacto a nivel de paciente (proporción de pacientes con TODAS sus lesiones malignas referidas).
Los IC por lesión y por paciente acotan el valor verdadero entre independencia completa y dependencia completa.
DDI y FITZPATRICK17K no tienen identificador de paciente: solo IC por imagen (pueden ser demasiado estrechos).

Uso (cmd, desde C:\\proyecto_agentes):
  python codigo\\incertidumbre.py --paquete modelos\\bsa_dermlip_r.joblib --milk features\\feats_milk_dermlip.npz --zeroshot modelos\\texto_dermlip.npz --ddi features\\feats_ddi_dermlip.npz --fitz features\\feats_fitz_dermlip.npz --midas features\\feats_midas_dermlip.npz --ddi2 features\\feats_ddi2_dermlip.npz --pad features\\feats_pad_dermlip.npz
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta

from bsa_agente import ACRAL, MALIGNOS, combinar, puntaje_zeroshot
from puntos_operacion import NOMBRE, cargar, clopper_pearson, remuestras, umbrales_milk
from validacion_ddi import Indice, p_mal

CON_PACIENTE = {"midas", "ddi2", "pad"}


def fmt(v, lo, hi):
    return f"{100 * v:.1f} ({100 * lo:.1f}-{100 * hi:.1f})"


def analizar(nombre, y, r, fot, pac, n_boot):
    filas = []
    for f in ["todos"] + [g for g in ["I-II", "III-IV", "V-VI", "sin dato"] if (fot == g).any()]:
        g = np.ones(len(y), bool) if f == "todos" else fot == f
        yy, rr, pp = y[g], r[g], pac[g]
        n = int(yy.sum())
        if n == 0:
            continue
        x = int((rr & (yy == 1)).sum())
        se = x / n
        cp = clopper_pearson(x, n)
        fila = {"conjunto": NOMBRE[nombre], "fototipo": f, "imagenes": int(g.sum()), "malignas": n,
                "perdidas": n - x, "sens_lesion_exacto": fmt(se, *cp)}
        if nombre in CON_PACIENTE:
            mal = pd.DataFrame({"p": pp[yy == 1], "r": rr[yy == 1]})
            por_pac = mal.groupby("p")["r"].all()
            n_p, x_p = len(por_pac), int(por_pac.sum())
            fila.update({"pacientes": int(len(np.unique(pp))), "pacientes_con_maligna": n_p})
            # bootstrap de pacientes
            sens_b = []
            for sel in remuestras(pp, n_boot):
                yb, rb = yy[sel], rr[sel]
                if yb.sum():
                    sens_b.append(rb[yb == 1].mean())
            sens_b = np.array(sens_b)
            lo, hi = np.percentile(sens_b, [2.5, 97.5])
            fila["sens_bootstrap_paciente"] = fmt(se, lo, hi) + (" DEGENERADO" if x == n else "")
            # Kish: n efectivo con el efecto de diseño
            if x < n:
                var_bin = se * (1 - se) / n
                deff = max(1.0, float(np.var(sens_b, ddof=1) / var_bin)) if var_bin > 0 else 1.0
                n_ef = n / deff
                metodo = f"Kish, efecto de diseño {deff:.2f}"
            else:
                n_ef, metodo = n_p, "cero fallos: n efectivo = pacientes con maligna (dependencia completa)"
            x_ef = se * n_ef  # Clopper-Pearson con conteos efectivos (no enteros)
            lo_k = beta.ppf(0.025, x_ef, n_ef - x_ef + 1) if x_ef > 0 else 0.0
            hi_k = beta.ppf(0.975, x_ef + 1, n_ef - x_ef) if x_ef < n_ef else 1.0
            fila["sens_exacto_ajustado_agrupamiento"] = fmt(se, lo_k, hi_k)
            fila["n_efectivo"] = round(n_ef, 1)
            fila["metodo_ajuste"] = metodo
            fila["sens_paciente_exacto"] = fmt(x_p / n_p, *clopper_pearson(x_p, n_p))
        else:
            fila["nota"] = "sin identificador de paciente: IC por imagen, posiblemente demasiado estrecho"
        filas.append(fila)
    return filas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paquete", required=True)
    ap.add_argument("--milk", required=True)
    ap.add_argument("--zeroshot", required=True)
    for k in NOMBRE:
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--salida", default="salidas")
    a = ap.parse_args()
    out = Path(a.salida) / "incertidumbre"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 80)

    P = joblib.load(a.paquete)
    U, T = umbrales_milk(P, a.milk, a.zeroshot, P["sens"])
    ind = Indice(P["X"], np.isin(P["dx"], MALIGNOS).astype(int), P["tono"])
    filas = []
    for k in NOMBRE:
        if not getattr(a, k):
            continue
        X, y, tono, fot, pac, sitio = cargar(k, getattr(a, k))
        if (pac == "").all():
            pac = np.arange(len(y)).astype(str)
        acral = np.array([bool(s) and any(w in s.lower() for w in ACRAL) for s in sitio])
        s_bsa = combinar(p_mal(P["clf"], X), ind.p(X, tono), P["regla"])
        s_zs = puntaje_zeroshot(X, T["T"], T["es_mal"])
        R = {"BSA": (s_bsa >= np.array([U["BSA"][t] for t in tono])) | acral,
             "Zero-shot": s_zs >= np.array([U["Zero-shot"][t] for t in tono])}
        for sistema, r in R.items():
            for f in analizar(k, y, r, fot, pac, a.bootstrap):
                filas.append({"sistema": sistema, **f})
        print(f"{NOMBRE[k]} listo")
    t = pd.DataFrame(filas)
    t.to_csv(out / "incertidumbre_sensibilidad.csv", index=False)
    print("\n" + t.to_string(index=False))
    print(f"\nGuardado {out / 'incertidumbre_sensibilidad.csv'}")


if __name__ == "__main__":
    main()
