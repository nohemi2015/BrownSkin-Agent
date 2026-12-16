"""Comparación de BrownSkin-Agent con sus piezas y con otros sistemas en puntos de operación equivalentes
(respuesta a los comentarios mayores 3, 6 y 7 del revisor).

Sistemas (todos con el MISMO paquete congelado; nada se reentrena):
  BSA            clasificador + evidencia (regla del paquete), umbral por tono de MILK10K, regla acral
  Clasificador   solo la regresión logística, umbral por tono fijado fuera de pliegue en MILK10K
  Evidencia      solo los casos parecidos, umbral por tono fijado fuera de pliegue en MILK10K
  Zero-shot      PanDerm/DermLIP sin entrenar, umbral por tono de MILK10K
  Referir todos  refiere el 100 %: sensibilidad 100 % por definición (comparador de "no hacer triaje")

Análisis, por conjunto (DDI, FITZPATRICK17K, MRA-MIDAS 15 cm, DDI-2, PAD-UFES-20):
  A. Punto de operación propio (preespecificado): sensibilidad, especificidad y tasa de referencia con IC95 por
     bootstrap de pacientes, límite inferior exacto (Clopper-Pearson) de la sensibilidad, malignas perdidas;
     por fototipo cuando existe.
  B. Misma sensibilidad (post hoc): cada sistema con el umbral global que alcanza la sensibilidad observada
     de BSA en ese conjunto -> especificidad y tasa de referencia, con diferencia pareada contra BSA.
  C. Misma tasa de referencia (post hoc): cada sistema con el umbral que refiere la misma fracción que BSA
     -> sensibilidad y malignas perdidas, con diferencia pareada contra BSA.
  D. AUROC con IC95 y diferencia pareada contra BSA.
  E. Curvas sensibilidad-tasa de referencia (CSV y PNG).
  Los IC son por bootstrap de pacientes (2,000 repeticiones); en B y C el umbral se recalcula en cada repetición.
  DDI y FITZPATRICK17K no tienen identificador de paciente: ahí se remuestrean imágenes.
  F. (opcional, --gpt4o) GPT-4o solo en DDI: referidas, rechazos y respuestas ilegibles por separado, y la
     política conservadora "rechazo = referir a un humano".

Uso (cmd, desde C:\\proyecto_agentes):
  python codigo\\puntos_operacion.py --paquete modelos\\bsa_dermlip_r.joblib --milk features\\feats_milk_dermlip.npz --zeroshot modelos\\texto_dermlip.npz --ddi features\\feats_ddi_dermlip.npz --fitz features\\feats_fitz_dermlip.npz --midas features\\feats_midas_dermlip.npz --ddi2 features\\feats_ddi2_dermlip.npz --pad features\\feats_pad_dermlip.npz --gpt4o directo=salidas\\base_ddi_gpt-4o\\puntajes.csv investigacion=salidas\\base_ddi_gpt-4o_investigacion\\puntajes.csv
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from bsa_agente import ACRAL, MALIGNOS, SEED, TONOS, cargar_conjunto, combinar, modelo, puntaje_zeroshot, \
    umbrales_y_especificidad
from validacion_ddi import Indice, p_mal, umbral

SISTEMAS = ["BSA", "Clasificador", "Evidencia", "Zero-shot"]
NOMBRE = {"ddi": "DDI", "fitz": "FITZPATRICK17K", "midas": "MRA-MIDAS", "ddi2": "DDI-2", "pad": "PAD-UFES-20"}


# ------------------------------------------------------------------------------------------ umbrales
def umbrales_milk(P, milk, zeroshot, sens):
    """Umbrales por tono de cada sistema, fijados SOLO con MILK10K (como en BSA y en ablacion.py)."""
    m = np.load(milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    dev = np.isin(m["split"].astype(str), ["train", "val"])
    Xd, yd, td = m["X"][dev, :D], m["dx"].astype(str)[dev], m["tone_group"].astype(str)[dev]
    md = np.isin(yd, MALIGNOS).astype(int)
    strat = pd.Series(yd) + "|" + pd.Series(td)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    oc, oe = np.zeros(len(yd)), np.zeros(len(yd))
    for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, strat):
        oc[f_te] = p_mal(modelo(P["C"]).fit(Xd[f_tr], yd[f_tr]), Xd[f_te])
        oe[f_te] = Indice(Xd[f_tr], md[f_tr], td[f_tr]).p(Xd[f_te], td[f_te])
    u = {"BSA": P["umbrales"],
         "Clasificador": umbrales_y_especificidad(oc, md, td, sens)[0],
         "Evidencia": umbrales_y_especificidad(oe, md, td, sens)[0]}
    t = np.load(zeroshot, allow_pickle=True)
    sz = puntaje_zeroshot(Xd, t["T"], t["es_mal"])
    u["Zero-shot"] = {g: umbral(sz[td == g], md[td == g], sens) for g in TONOS}
    u["Zero-shot"]["desconocido"] = umbral(sz, md, sens)
    rehecho = umbrales_y_especificidad(combinar(oc, oe, P["regla"]), md, td, sens)[0]
    print("Comprobación: umbrales de BSA recalculados = paquete:",
          all(abs(rehecho[g] - P["umbrales"][g]) < 1e-9 for g in TONOS))
    return u, t


# ------------------------------------------------------------------------------------------ conjuntos
def cargar(nombre, ruta):
    """X, y, tono (escala BSA), fototipo, paciente, sitio."""
    if nombre in ("ddi", "fitz"):
        X, y, tono, fot, dx, archivo, comp = cargar_conjunto(nombre, ruta)
        return X, y, tono, fot, archivo, np.array([""] * len(y))  # sin id de paciente: se remuestrean imágenes
    e = np.load(ruta, allow_pickle=True)
    if nombre == "midas":
        sel = (e["midas_distance"].astype(str) == "6in") & (e["maligna"].astype(int) >= 0)
        return (e["X"][sel], e["maligna"].astype(int)[sel], e["tono"].astype(str)[sel], e["fototipo"].astype(str)[sel],
                e["midas_record_id"].astype(str)[sel], e["sitio"].astype(str)[sel])
    from evaluar_secundarios import cargar as cargar_sec
    X, df, _ = cargar_sec(nombre, ruta)
    return (X, df["y"].to_numpy(int), df["tono"].to_numpy(str), df["fototipo"].to_numpy(str),
            df["paciente"].to_numpy(str), np.array([""] * len(df)))


# ------------------------------------------------------------------------------------------ métricas
def tasas(y, r):
    sens = r[y == 1].mean() if (y == 1).any() else np.nan
    esp = 1 - r[y == 0].mean() if (y == 0).any() else np.nan
    return sens, esp, r.mean() if len(r) else np.nan


def umbral_referencia(s, tasa):
    """Umbral con el que se refiere (s >= umbral) aproximadamente la fracción `tasa`."""
    if tasa >= 1:
        return -np.inf
    k = int(np.ceil(tasa * len(s)))
    return np.inf if k == 0 else np.sort(s)[::-1][k - 1]


def clopper_pearson(x, n):
    if n == 0:
        return np.nan, np.nan
    lo = beta.ppf(0.025, x, n - x + 1) if x > 0 else 0.0
    hi = beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
    return lo, hi


def remuestras(grupos, n, seed=SEED):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(grupos, return_inverse=True)
    miembros = [np.where(inv == k)[0] for k in range(inv.max() + 1)]
    for _ in range(n):
        yield np.concatenate([miembros[k] for k in rng.integers(0, len(miembros), len(miembros))])


def ic(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


def fmt(x, lo=None, hi=None, d=3):
    if x is None or x != x:
        return ""
    return f"{x:.{d}f}" + (f" [{lo:.{d}f}, {hi:.{d}f}]" if lo is not None and lo == lo else "")


def analizar_conjunto(nombre, datos, P, U, T, n_boot):
    X, y, tono, fot, pac, sitio = datos
    if (pac == "").all():
        pac = np.arange(len(y)).astype(str)
    ind = Indice(P["X"], np.isin(P["dx"], MALIGNOS).astype(int), P["tono"])
    pc = p_mal(P["clf"], X)
    pe = ind.p(X, tono)
    S = {"BSA": combinar(pc, pe, P["regla"]), "Clasificador": pc, "Evidencia": pe,
         "Zero-shot": puntaje_zeroshot(X, T["T"], T["es_mal"])}
    acral = np.array([bool(s) and any(w in s.lower() for w in ACRAL) for s in sitio])
    R = {k: S[k] >= np.array([U[k][t] for t in tono]) for k in SISTEMAS}
    R["BSA"] = R["BSA"] | acral
    R["Referir todos"] = np.ones(len(y), bool)
    sist_dec = SISTEMAS + ["Referir todos"]

    s_bsa, _, ref_bsa = tasas(y, R["BSA"])
    fototipos = ["todos"] + [f for f in ["I-II", "III-IV", "V-VI", "sin dato"] if (fot == f).any()]
    print(f"\n=== {NOMBRE[nombre]}: {len(y)} imágenes, {len(np.unique(pac))} pacientes/unidades, {y.sum()} malignas; "
          f"BSA: sensibilidad {s_bsa:.3f}, refiere {ref_bsa:.3f}, pierde {int(((y == 1) & ~R['BSA']).sum())}")

    # --- estadísticos en cada remuestra (pareados: la misma remuestra para todos los sistemas)
    B = {"nat": {(k, f): [] for k in sist_dec for f in fototipos}, "auc": {k: [] for k in SISTEMAS},
         "msens": {k: [] for k in SISTEMAS}, "mref": {k: [] for k in SISTEMAS}}
    for sel in remuestras(pac, n_boot):
        yb, fb = y[sel], fot[sel]
        for k in sist_dec:
            rb = R[k][sel]
            for f in fototipos:
                g = np.ones(len(sel), bool) if f == "todos" else fb == f
                B["nat"][(k, f)].append(tasas(yb[g], rb[g]))
        if 0 < yb.sum() < len(yb):
            for k in SISTEMAS:
                sb = S[k][sel]
                B["auc"][k].append(roc_auc_score(yb, sb))
                u = umbral(sb, yb, s_bsa)                       # B: misma sensibilidad que BSA
                B["msens"][k].append(tasas(yb, sb >= u)[1:])
                u = umbral_referencia(sb, ref_bsa)              # C: misma tasa de referencia que BSA
                B["mref"][k].append(tasas(yb, sb >= u)[0])

    # A. punto de operación propio
    filas_a = []
    for k in sist_dec:
        for f in fototipos:
            g = np.ones(len(y), bool) if f == "todos" else fot == f
            yy, rr = y[g], R[k][g]
            se, es, rf = tasas(yy, rr)
            b = np.array(B["nat"][(k, f)], float)
            x = int(((yy == 1) & rr).sum())
            cp = clopper_pearson(x, int(yy.sum()))
            filas_a.append({"conjunto": NOMBRE[nombre], "sistema": k, "fototipo": f, "imagenes": int(g.sum()),
                            "malignas": int(yy.sum()), "malignas_perdidas": int(((yy == 1) & ~rr).sum()),
                            "sensibilidad_IC95": fmt(se, *ic(b[:, 0])),
                            "sens_IC95_exacto": fmt(se, *cp),
                            "especificidad_IC95": fmt(es, *ic(b[:, 1])),
                            "referencia_IC95": fmt(rf, *ic(b[:, 2]))})

    # B, C, D: puntos equivalentes y AUROC, con diferencias pareadas contra BSA
    filas_b = []
    for k in SISTEMAS:
        se_u = umbral(S[k], y, s_bsa)
        _, es_b, rf_b = tasas(y, S[k] >= se_u)
        u2 = umbral_referencia(S[k], ref_bsa)
        se_c, _, rf_c = tasas(y, S[k] >= u2)
        perd_c = int(((y == 1) & (S[k] < u2)).sum())
        auc = roc_auc_score(y, S[k]) if 0 < y.sum() < len(y) else np.nan
        mb, mc = np.array(B["msens"][k]), np.array(B["mref"][k])
        mb0, mc0 = np.array(B["msens"]["BSA"]), np.array(B["mref"]["BSA"])
        ak, a0 = np.array(B["auc"][k]), np.array(B["auc"]["BSA"])
        fila = {"conjunto": NOMBRE[nombre], "sistema": k,
                "AUROC_IC95": fmt(auc, *ic(ak)),
                f"espec_a_sens_{s_bsa:.3f}": fmt(es_b, *ic(mb[:, 0])),
                f"refiere_a_sens_{s_bsa:.3f}": fmt(rf_b, *ic(mb[:, 1])),
                f"sens_a_refiere_{rf_c:.3f}": fmt(se_c, *ic(mc)),
                "perdidas_a_misma_referencia": perd_c}
        if k != "BSA":
            fila["dif_AUROC_vs_BSA"] = fmt(auc - roc_auc_score(y, S["BSA"]), *ic(ak - a0))
            fila["dif_espec_vs_BSA_misma_sens"] = fmt(es_b - tasas(y, S["BSA"] >= umbral(S["BSA"], y, s_bsa))[1],
                                                      *ic(mb[:, 0] - mb0[:, 0]))
            fila["dif_sens_vs_BSA_misma_referencia"] = fmt(
                se_c - tasas(y, S["BSA"] >= umbral_referencia(S["BSA"], ref_bsa))[0], *ic(mc - mc0))
        filas_b.append(fila)

    # E. curvas sensibilidad - tasa de referencia
    curvas = []
    for k in SISTEMAS:
        o = np.argsort(-S[k])
        tp = np.cumsum(y[o]) / max(y.sum(), 1)
        rf = np.arange(1, len(y) + 1) / len(y)
        paso = max(1, len(y) // 400)
        for i in list(range(0, len(y), paso)) + [len(y) - 1]:
            curvas.append({"conjunto": NOMBRE[nombre], "sistema": k, "umbral": float(S[k][o[i]]),
                           "tasa_referencia": float(rf[i]), "sensibilidad": float(tp[i])})
    puntos = {k: tasas(y, R[k])[::2] for k in sist_dec}
    return filas_a, filas_b, curvas, puntos


def graficar(curvas, puntos, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = pd.DataFrame(curvas)
    conj = list(dict.fromkeys(c["conjunto"]))
    fig, ejes = plt.subplots(1, len(conj), figsize=(4 * len(conj), 4), squeeze=False)
    ETIQUETA = {"BSA": "BSA", "Clasificador": "Classifier only", "Evidencia": "Evidence only", "Zero-shot": "PanDerm zero-shot"}
    colores = {"BSA": "#1f4e79", "Clasificador": "#c55a11", "Evidencia": "#548235", "Zero-shot": "#7f7f7f"}
    for ax, n in zip(ejes[0], conj):
        for k in SISTEMAS:
            d = c[(c["conjunto"] == n) & (c["sistema"] == k)]
            ax.plot(d["tasa_referencia"], d["sensibilidad"], color=colores[k], lw=1.4, label=ETIQUETA[k])
            se, rf = puntos[n][k]
            ax.plot(rf, se, "o", color=colores[k], ms=5)
        ax.plot([0, 1], [0, 1], ":", color="#bbbbbb", lw=1, label="Random referral")
        ax.plot(1, 1, "s", color="black", ms=5, label="Refer all")
        ax.set_title(n, fontsize=10)
        ax.set_xlabel("Referral rate")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    ejes[0][0].set_ylabel("Sensitivity")
    ejes[0][0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    print(f"Figura: {ruta}")


def resumen_gpt4o(entradas):
    filas = []
    for e in entradas:
        nombre, ruta = e.split("=", 1)
        d = pd.read_csv(ruta)
        d["rechazo"] = d["rechazo"].astype(str).str.lower().eq("true")
        ilegible = d["puntaje"].isna() & ~d["rechazo"]
        ref = d["referir"].astype(str).str.lower().eq("true") & ~d["rechazo"]
        for f in ["todos"] + sorted(d["fototipo"].astype(str).unique()):
            g = np.ones(len(d), bool) if f == "todos" else (d["fototipo"].astype(str) == f).to_numpy()
            y = d["maligna"].to_numpy(int)[g]
            r, rc, il = ref.to_numpy()[g], d["rechazo"].to_numpy()[g], ilegible.to_numpy()[g]
            cons = r | rc  # política conservadora: un rechazo se envía a un humano (= referir)
            filas.append({"prompt": nombre, "fototipo": f, "imagenes": int(g.sum()), "malignas": int(y.sum()),
                          "referidas": int(r.sum()), "rechazos": int(rc.sum()), "rechazos_malignas": int((rc & (y == 1)).sum()),
                          "ilegibles": int(il.sum()),
                          "perdidas_rechazo_como_no_referir": int(((y == 1) & ~r).sum()),
                          "sens_rechazo_como_no_referir": round(float(r[y == 1].mean()), 3) if y.sum() else None,
                          "perdidas_rechazo_a_humano": int(((y == 1) & ~cons).sum()),
                          "sens_rechazo_a_humano": round(float(cons[y == 1].mean()), 3) if y.sum() else None,
                          "refiere_rechazo_a_humano": round(float(cons.mean()), 3)})
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paquete", required=True)
    ap.add_argument("--milk", required=True)
    ap.add_argument("--zeroshot", required=True)
    for k in NOMBRE:
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--gpt4o", nargs="*", default=[], help="nombre=salidas\\base_ddi_...\\puntajes.csv")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--salida", default="salidas")
    a = ap.parse_args()
    out = Path(a.salida) / "puntos_operacion"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)

    P = joblib.load(a.paquete)
    U, T = umbrales_milk(P, a.milk, a.zeroshot, P["sens"])
    A, Bt, curvas, puntos = [], [], [], {}
    for k in NOMBRE:
        if getattr(a, k):
            fa, fb, cu, pu = analizar_conjunto(k, cargar(k, getattr(a, k)), P, U, T, a.bootstrap)
            A += fa
            Bt += fb
            curvas += cu
            puntos[NOMBRE[k]] = pu
            print(pd.DataFrame(fa).query("fototipo == 'todos'").drop(columns=["conjunto", "fototipo"]).to_string(index=False))
            print(pd.DataFrame(fb).drop(columns=["conjunto"]).to_string(index=False))
    pd.DataFrame(A).to_csv(out / "A_punto_propio.csv", index=False)
    pd.DataFrame(Bt).to_csv(out / "BCD_puntos_equivalentes_auroc.csv", index=False)
    pd.DataFrame(curvas).to_csv(out / "E_curvas.csv", index=False)
    try:
        graficar(curvas, puntos, out / "E_curvas_sensibilidad_referencia.png")
    except ImportError:
        print("Aviso: falta matplotlib (pip install matplotlib); no se hizo la figura, pero E_curvas.csv sí se guardó.")
    if a.gpt4o:
        g = resumen_gpt4o(a.gpt4o)
        g.to_csv(out / "F_gpt4o_rechazos.csv", index=False)
        print("\nGPT-4o solo en DDI (rechazos por separado):")
        print(g.to_string(index=False))
    print(f"\nTodo en {out}")


if __name__ == "__main__":
    main()
