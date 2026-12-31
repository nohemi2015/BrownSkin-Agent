"""Verificación independiente de la comparación a puntos emparejados (Tabla S10 del suplemento).

Objetivo: comprobar, con código escrito aparte, que los números de BCD_puntos_equivalentes_auroc.csv
(producidos por puntos_operacion.py) salen de lo que describen Métodos y la sección S3:
  - meta de referencia q = fracción referida por la decisión congelada de BSA; meta de sensibilidad = su sensibilidad;
  - misma tasa de referencia: se refieren las k = ceil(q*n) lesiones de puntaje más alto (empates referidos);
  - misma sensibilidad: umbral = puntaje maligno en la posición floor((1-s)*n1) de los puntajes malignos ordenados
    de menor a mayor; se refiere si puntaje >= umbral;
  - sin regla acral en los puntos emparejados (sí en la decisión congelada que fija las metas);
  - bootstrap pareado de 2,000 remuestras por paciente (MRA-MIDAS, DDI-2, PAD-UFES-20) o por imagen (DDI, FITZ),
    con las metas fijas en el valor de la muestra completa y los umbrales de TODOS los sistemas recalculados;
    se saltan las remuestras sin las dos clases.

Paso 1 (--exportar) usa el código del repositorio SOLO para obtener los puntajes por lesión (no es lo que se verifica).
Paso 2 (--verificar) NO importa nada del repositorio: reimplementa emparejamiento, AUROC y bootstrap con su propio
generador aleatorio (semilla distinta) y compara con el CSV original. Los valores puntuales deben coincidir exactamente
(a 3 decimales); los intervalos, dentro del error de Monte Carlo (tolerancia 0.02 por defecto).

Uso (cmd, desde C:\\proyecto_agentes, con el venv activado):
  python codigo\\verificar_emparejado.py --exportar --paquete modelos\\bsa_dermlip_r.joblib --milk features\\feats_milk_dermlip.npz --zeroshot modelos\\texto_dermlip.npz --ddi features\\feats_ddi_dermlip.npz --fitz features\\feats_fitz_dermlip.npz --midas features\\feats_midas_dermlip.npz --ddi2 features\\feats_ddi2_dermlip.npz --pad features\\feats_pad_dermlip.npz
  python codigo\\verificar_emparejado.py --verificar --original salidas\\puntos_operacion\\BCD_puntos_equivalentes_auroc.csv
"""
import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SISTEMAS = ["BSA", "Clasificador", "Evidencia", "Zero-shot"]
SALIDA = Path("salidas") / "verificacion_emparejado"


# ============================================================ paso 1: exportar puntajes (usa el repositorio)
def exportar(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import joblib
    from puntos_operacion import NOMBRE, cargar, umbrales_milk
    from bsa_agente import ACRAL, MALIGNOS, combinar, puntaje_zeroshot
    from validacion_ddi import Indice, p_mal

    P = joblib.load(a.paquete)
    U, T = umbrales_milk(P, a.milk, a.zeroshot, P["sens"])
    filas = []
    for k, nombre in NOMBRE.items():
        ruta = getattr(a, k)
        if not ruta:
            continue
        X, y, tono, fot, pac, sitio = cargar(k, ruta)
        if (pac == "").all():
            pac = np.array([f"img{i}" for i in range(len(y))])
        ind = Indice(P["X"], np.isin(P["dx"], MALIGNOS).astype(int), P["tono"])
        pc = p_mal(P["clf"], X)
        pe = ind.p(X, tono)
        S = {"BSA": combinar(pc, pe, P["regla"]), "Clasificador": pc, "Evidencia": pe,
             "Zero-shot": puntaje_zeroshot(X, T["T"], T["es_mal"])}
        acral = np.array([bool(s) and any(w in s.lower() for w in ACRAL) for s in sitio])
        dec = (S["BSA"] >= np.array([U["BSA"][t] for t in tono])) | acral
        df = pd.DataFrame({"conjunto": nombre, "unidad": pac, "y": y.astype(int), "tono": tono,
                           "decision_bsa_congelada": dec.astype(int)})
        for s in SISTEMAS:
            df["puntaje_" + s] = S[s]
        filas.append(df)
        print(f"{nombre}: {len(df)} lesiones, {df['unidad'].nunique()} unidades, {int(y.sum())} malignas, "
              f"BSA congelado pierde {int(((y == 1) & ~dec).sum())}")
    SALIDA.mkdir(parents=True, exist_ok=True)
    out = SALIDA / "puntajes_por_lesion.csv"
    pd.concat(filas).to_csv(out, index=False, float_format="%.10g")
    print(f"\nGuardado: {out}")


# ============================================================ paso 2: verificación independiente
def corte_referencia(s, q):
    """Umbral que refiere las k = ceil(q*n) lesiones de puntaje más alto (empates en el corte también se refieren)."""
    n = len(s)
    k = math.ceil(round(q * n, 9))
    if k >= n:
        return -np.inf
    if k <= 0:
        return np.inf
    return np.sort(s)[n - k]          # k-ésimo más alto


def corte_sensibilidad(s, y, sens, exacta=True):
    """Puntaje maligno en la posición floor((1-sens)*n1) de los malignos en orden ascendente.
    exacta=True redondea antes del piso (con sens = x/n1, la posición es exactamente el número de pérdidas);
    exacta=False aplica el piso al número en coma flotante, que puede quedar una posición abajo (p. ej. 0.99999 -> 0)."""
    m = np.sort(s[y == 1])
    v = (1 - sens) * len(m)
    j = math.floor(round(v, 9)) if exacta else math.floor(v)
    return m[min(j, len(m) - 1)]


def auroc(y, s):
    """AUROC de Mann-Whitney con empates (rangos medios), sin sklearn."""
    o = np.argsort(s, kind="mergesort")
    ss = s[o]
    r = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def medidas(y, S, q, sens, exacta=True):
    """Para cada sistema: AUROC, especificidad y referencia a la sensibilidad meta, sensibilidad y perdidas a la referencia meta."""
    r = {}
    for k in SISTEMAS:
        s = S[k]
        u1 = corte_sensibilidad(s, y, sens, exacta)
        ref1 = s >= u1
        u2 = corte_referencia(s, q)
        ref2 = s >= u2
        r[k] = {"auc": auroc(y, s),
                "esp": 1 - ref1[y == 0].mean(), "ref": ref1.mean(),
                "sens": ref2[y == 1].mean(), "perdidas": int(((y == 1) & ~ref2).sum())}
    return r


def leer(celda):
    """'0.993 [0.983, 1.000]' -> (0.993, 0.983, 1.000)."""
    if not isinstance(celda, str):
        return (float(celda), None, None) if celda == celda else (None, None, None)
    v = [float(x) for x in re.findall(r"-?\d+\.\d+|-?\d+", celda)]
    return (v[0], v[1], v[2]) if len(v) >= 3 else (v[0], None, None)


def verificar(a):
    D = pd.read_csv(SALIDA / "puntajes_por_lesion.csv", dtype={"unidad": str})
    O = pd.read_csv(a.original)
    rng = np.random.Generator(np.random.PCG64(a.semilla))
    comp = []
    convenciones = []
    for nombre, d in D.groupby("conjunto", sort=False):
        y = d["y"].to_numpy(int)
        S = {k: d["puntaje_" + k].to_numpy(float) for k in SISTEMAS}
        dec = d["decision_bsa_congelada"].to_numpy(bool)
        q, sens = dec.mean(), dec[y == 1].mean()
        o = O[O["conjunto"] == nombre].set_index("sistema")
        col = lambda pre: next(c for c in O.columns if c.startswith(pre) and o[c].notna().any())
        c_esp, c_ref, c_sens = col("espec_a_sens_"), col("refiere_a_sens_"), col("sens_a_refiere_")
        # ¿qué convención del piso reproduce los valores puntuales originales?
        aciertos = {}
        for ex in (True, False):
            m = medidas(y, S, q, sens, ex)
            aciertos[ex] = sum(abs(round(m[k]["esp"], 3) - leer(o.loc[k, c_esp])[0]) < 6e-4 and
                               abs(round(m[k]["ref"], 3) - leer(o.loc[k, c_ref])[0]) < 6e-4 for k in SISTEMAS)
        exacta = aciertos[True] >= aciertos[False]
        if aciertos[True] != aciertos[False]:
            convenciones.append(f"{nombre}: el original coincide con el piso {'exacto' if exacta else 'en coma flotante'} "
                                f"({aciertos[exacta]} de 4 sistemas; la otra convención, {aciertos[not exacta]} de 4). "
                                f"Posición (1-s)*n1 = {(1 - sens) * int(y.sum())!r}.")
        base = medidas(y, S, q, sens, exacta)

        # bootstrap pareado por unidad (paciente o imagen)
        codigos, inv = np.unique(d["unidad"].to_numpy(str), return_inverse=True)
        miembros = [np.flatnonzero(inv == u) for u in range(len(codigos))]
        reps = []
        for _ in range(a.bootstrap):
            sel = np.concatenate([miembros[u] for u in rng.integers(0, len(miembros), len(miembros))])
            yb = y[sel]
            if 0 < yb.sum() < len(yb):
                reps.append(medidas(yb, {k: S[k][sel] for k in SISTEMAS}, q, sens, exacta))

        def ic(f):
            v = np.array([f(r) for r in reps], float)
            return np.percentile(v, 2.5), np.percentile(v, 97.5)

        print(f"\n=== {nombre}: n={len(y)}, unidades={len(codigos)}, malignas={y.sum()}, "
              f"meta referencia={q:.3f}, meta sensibilidad={sens:.3f}, remuestras válidas={len(reps)}")

        def anota(sistema, medida, nuevo, lo, hi, celda):
            v0, lo0, hi0 = leer(celda)
            ok_p = v0 is not None and abs(round(nuevo, 3) - v0) < 5e-4 + 1e-9
            ok_i = lo0 is None or (abs(lo - lo0) <= a.tol and abs(hi - hi0) <= a.tol)
            comp.append({"conjunto": nombre, "sistema": sistema, "medida": medida,
                         "original": celda, "independiente": f"{nuevo:.3f} [{lo:.3f}, {hi:.3f}]",
                         "valor_coincide": ok_p, "IC_dentro_de_tolerancia": ok_i})

        for k in SISTEMAS:
            b = base[k]
            anota(k, "AUROC", b["auc"], *ic(lambda r: r[k]["auc"]), o.loc[k, "AUROC_IC95"])
            anota(k, "especificidad a sens. emparejada", b["esp"], *ic(lambda r: r[k]["esp"]), o.loc[k, c_esp])
            anota(k, "referencia a sens. emparejada", b["ref"], *ic(lambda r: r[k]["ref"]), o.loc[k, c_ref])
            anota(k, "sensibilidad a referencia emparejada", b["sens"], *ic(lambda r: r[k]["sens"]), o.loc[k, c_sens])
            p0 = int(o.loc[k, "perdidas_a_misma_referencia"])
            comp.append({"conjunto": nombre, "sistema": k, "medida": "perdidas a referencia emparejada",
                         "original": str(p0), "independiente": str(b["perdidas"]),
                         "valor_coincide": p0 == b["perdidas"], "IC_dentro_de_tolerancia": True})
            if k != "BSA":
                anota(k, "dif. AUROC vs BSA", b["auc"] - base["BSA"]["auc"],
                      *ic(lambda r: r[k]["auc"] - r["BSA"]["auc"]), o.loc[k, "dif_AUROC_vs_BSA"])
                anota(k, "dif. especificidad vs BSA", b["esp"] - base["BSA"]["esp"],
                      *ic(lambda r: r[k]["esp"] - r["BSA"]["esp"]), o.loc[k, "dif_espec_vs_BSA_misma_sens"])
                anota(k, "dif. sensibilidad vs BSA", b["sens"] - base["BSA"]["sens"],
                      *ic(lambda r: r[k]["sens"] - r["BSA"]["sens"]), o.loc[k, "dif_sens_vs_BSA_misma_referencia"])

    C = pd.DataFrame(comp)
    SALIDA.mkdir(parents=True, exist_ok=True)
    C.to_csv(SALIDA / "comparacion.csv", index=False)
    malp = C[~C["valor_coincide"]]
    mali = C[~C["IC_dentro_de_tolerancia"]]
    if convenciones:
        print("\nCONVENCIÓN DEL PISO EN LA META DE SENSIBILIDAD (anotar en S3):")
        for c in convenciones:
            print("  " + c)
    print(f"\nComparaciones: {len(C)}")
    print(f"Valores puntuales que coinciden: {int(C['valor_coincide'].sum())} de {len(C)}")
    print(f"Intervalos dentro de ±{a.tol}: {int(C['IC_dentro_de_tolerancia'].sum())} de {len(C)}")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    if len(malp):
        print("\nVALORES PUNTUALES QUE NO COINCIDEN:\n" + malp.to_string(index=False))
    if len(mali):
        print("\nINTERVALOS FUERA DE TOLERANCIA (revisar; puede ser error de Monte Carlo):\n" + mali.to_string(index=False))
    if not len(malp) and not len(mali):
        print("\nTodo coincide.")
    print(f"\nDetalle en {SALIDA / 'comparacion.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exportar", action="store_true")
    ap.add_argument("--verificar", action="store_true")
    ap.add_argument("--paquete")
    ap.add_argument("--milk")
    ap.add_argument("--zeroshot")
    for k in ["ddi", "fitz", "midas", "ddi2", "pad"]:
        ap.add_argument(f"--{k}")
    ap.add_argument("--original", default=str(Path("salidas") / "puntos_operacion" / "BCD_puntos_equivalentes_auroc.csv"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=20261230)
    ap.add_argument("--tol", type=float, default=0.02)
    a = ap.parse_args()
    if a.exportar:
        exportar(a)
    if a.verificar:
        verificar(a)
    if not (a.exportar or a.verificar):
        ap.print_help()


if __name__ == "__main__":
    main()
