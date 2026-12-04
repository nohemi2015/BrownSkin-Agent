"""Pruebas secundarias de BrownSkin-Agent CONGELADO en DDI-2 y PAD-UFES-20. Se corre una sola vez por conjunto.

PLAN DEFINIDO ANTES DE VER RESULTADOS (no cambiar después de correr):
- Sistemas: BSA congelado (paquete indicado, el mismo de MIDAS) y PanDerm zero-shot con umbrales de MILK10k.
- DDI-2 (Stanford, pacientes mayormente asiáticos): tono del agente = fototipo del conjunto
  (I-II -> claro, III-IV -> medio, V-VI -> oscuro). Análisis: todas las fotos y el subconjunto comparable
  (diagnósticos con equivalente en MILK10k, definido en la fase 1).
- PAD-UFES-20 (Brasil, fotos de celular): el fototipo falta sobre todo en lesiones benignas, así que usarlo
  filtraría la etiqueta; por eso el agente recibe tono DESCONOCIDO en todas las fotos (umbral general).
  Análisis: todas las fotos y solo las biopsiadas. Queratosis actínica (ACK) = no maligna, como en MILK10k.
  El fototipo se usa solo para describir resultados, nunca para decidir.
- Métricas: sensibilidad, especificidad, tasa de referencia, malignas perdidas, AUROC con IC95 por bootstrap
  de PACIENTES (2000 repeticiones), por fototipo cuando existe.

Uso (cmd, desde C:\\proyecto_agentes):
  python codigo\\evaluar_secundarios.py --conjunto ddi2 --npz features\\feats_ddi2_dermlip.npz --paquete modelos\\bsa_dermlip_r.joblib --zeroshot modelos\\texto_dermlip.npz
  python codigo\\evaluar_secundarios.py --conjunto pad  --npz features\\feats_pad_dermlip.npz  --paquete modelos\\bsa_dermlip_r.joblib --zeroshot modelos\\texto_dermlip.npz
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluar_midas import tabla_metricas

GRUPO = {"I-II": "claro_3-5", "III-IV": "medio_2", "V-VI": "oscuro_0-1"}
ETIQ_PAD = {1: "I-II", 2: "I-II", 3: "III-IV", 4: "III-IV", 5: "V-VI", 6: "V-VI"}


def cargar(conjunto, npz):
    e = np.load(npz, allow_pickle=True)
    if conjunto == "ddi2":
        from validacion_ddi2 import subconjuntos
        y = e["malignant"].astype(int)
        fot = pd.Series(e["fototipo"].astype(str)).where(lambda s: s.isin(GRUPO), "sin dato")
        df = pd.DataFrame({"archivo": e["foto"].astype(str), "paciente": e["paciente"].astype(str), "y": y,
                           "diagnostico": e["dx"].astype(str), "fototipo": fot,
                           "tono": fot.map(GRUPO).fillna("desconocido")})
        sub = subconjuntos(y, e["dx"].astype(str), e["presentacion"].astype(str))
        subconj = {"todas": np.ones(len(df), bool), "comparables": sub["comparables"]}
    else:
        y = e["malignant"].astype(int)
        df = pd.DataFrame({"archivo": e["img"].astype(str), "paciente": e["paciente"].astype(str), "y": y,
                           "diagnostico": e["dx"].astype(str),
                           "fototipo": pd.Series(e["fitz"].astype(int)).map(ETIQ_PAD).fillna("sin dato"),
                           "tono": "desconocido"})
        subconj = {"todas": np.ones(len(df), bool), "biopsiadas": e["biopsia"].astype(bool)}
    return e["X"], df, subconj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conjunto", required=True, choices=["ddi2", "pad"])
    ap.add_argument("--npz", required=True)
    ap.add_argument("--paquete", required=True)
    ap.add_argument("--zeroshot", default=None)
    ap.add_argument("--milk", default="features/feats_milk_dermlip.npz")
    ap.add_argument("--sens-zs", type=float, default=0.99)
    ap.add_argument("--salida", default="salidas")
    a = ap.parse_args()

    import joblib
    from bsa_agente import analizar, puntaje_zeroshot
    from validacion_ddi import umbral

    P = joblib.load(a.paquete)
    X, df, subconj = cargar(a.conjunto, a.npz)
    if X.shape[1] != P["dims"]:
        raise SystemExit("Las features no son del mismo modelo que el paquete de BSA.")
    print(f"{a.conjunto}: {len(df)} imágenes, {df['paciente'].nunique()} pacientes, {df['y'].sum()} malignas")
    print(df.groupby("fototipo")["y"].agg(imagenes="size", malignas="sum").to_string())

    H = [analizar(P, X[i], df.at[i, "tono"], "") for i in range(len(df))]
    df["p_bsa"] = [h["combinada"] for h in H]
    df["referir_bsa"] = [h["verificador"]["referir"] for h in H]
    df["fuera_dominio"] = [any(t.startswith("La imagen se parece poco") for t in h["verificador"]["alertas"]) for h in H]

    if a.zeroshot:
        t = np.load(a.zeroshot, allow_pickle=True)
        m = np.load(a.milk, allow_pickle=True)
        D = m["X"].shape[1] // 2
        dv = np.isin(m["split"].astype(str), ["train", "val"])
        sm = puntaje_zeroshot(m["X"][dv, :D], t["T"], t["es_mal"])
        ym = np.isin(m["dx"].astype(str)[dv], ["MEL", "BCC", "SCCKA", "MAL_OTH"]).astype(int)
        tm = m["tone_group"].astype(str)[dv]
        u = {g: umbral(sm[tm == g], ym[tm == g], a.sens_zs) for g in ["oscuro_0-1", "medio_2", "claro_3-5"]}
        u["desconocido"] = umbral(sm, ym, a.sens_zs)
        df["p_zs"] = puntaje_zeroshot(X, t["T"], t["es_mal"])
        df["referir_zs"] = df["p_zs"] >= df["tono"].map(u)

    filas = []
    for nombre, sel in subconj.items():
        d = df[sel].reset_index(drop=True)
        for f in tabla_metricas(d, "p_bsa", "referir_bsa", "BSA"):
            filas.append({"analisis": nombre, **f})
        if a.zeroshot:
            for f in tabla_metricas(d, "p_zs", "referir_zs", "PanDerm zero-shot"):
                filas.append({"analisis": nombre, **f})
    out = Path(a.salida) / f"secundario_{a.conjunto}_{Path(a.paquete).stem}"
    out.mkdir(parents=True, exist_ok=True)
    met = pd.DataFrame(filas)
    met.to_csv(out / "metricas.csv", index=False)
    df.to_csv(out / "decisiones.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n" + met.to_string(index=False))
    print(f"\nAlerta de fuera de dominio: {df['fuera_dominio'].mean():.1%} de las imágenes")
    perdidas = df[(df["y"] == 1) & ~df["referir_bsa"]]
    print(f"\nMalignas que BSA no refirió ({len(perdidas)}):")
    print(perdidas[["archivo", "diagnostico", "fototipo", "p_bsa"]].to_string(index=False))
    print(f"\nResultados en {out}")


if __name__ == "__main__":
    main()
