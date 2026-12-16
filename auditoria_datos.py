"""Auditoría de datos de BrownSkin-Agent (respuesta al comentario mayor 1 y menores 1, 3 y 5 del revisor).

Responde, con los mismos archivos que usa BSA:
  1. Conteos de MILK10K por lesión e imagen: conjunto completo, entrenamiento / validación / prueba interna,
     memoria de casos y cada pliegue fuera de pliegue (los mismos 5 pliegues de `bsa_agente.py preparar`).
     Comprueba que las dos imágenes de cada lesión estén en la misma partición y busca un identificador de
     paciente (MILK10K no suele traerlo: entonces se declara el riesgo residual).
  2. Cómo se confirmó cada diagnóstico (columna de tipo de confirmación de ISIC), por partición, por
     diagnóstico y en la memoria: dice si la memoria es 100 % "biopsy-confirmed" o no.
  3. Casi-duplicados (similitud coseno de los embeddings clínicos) entre cada pliegue fuera de pliegue y su
     memoria, entre validación y entrenamiento, entre la prueba interna y el desarrollo, y entre cada conjunto
     externo y la memoria congelada.
  4. Composición de MRA-MIDAS por fototipo, incluido "sin dato" (corrige la Tabla 6), y disponibilidad del
     sitio anatómico.
  5. Un manifiesto de la partición (ids de lesión e imagen de ISIC, partición, pliegue, tono, diagnóstico,
     si está en la memoria) para publicarlo en el repositorio.

No entrena nada ni cambia el paquete. Todo sale en salidas\\auditoria.

Uso (cmd, desde C:\\proyecto_agentes):
  python codigo\\auditoria_datos.py --csv splits\\milk10k_split_por_lesion.csv --milk features\\feats_milk_dermlip.npz --paquete modelos\\bsa_dermlip_r.joblib --externo ddi=features\\feats_ddi_dermlip.npz fitz=features\\feats_fitz_dermlip.npz midas=features\\feats_midas_dermlip.npz ddi2=features\\feats_ddi2_dermlip.npz pad=features\\feats_pad_dermlip.npz
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from validacion_ddi import MALIGNOS, SEED

CORTES = (0.95, 0.98, 0.999)  # 0.999 ~ la misma foto; 0.95-0.98 ~ misma lesión o lesión vecina


def normal(X):
    X = np.asarray(X, np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def mas_parecido(Q, M, lote=2048):
    """Similitud coseno máxima de cada fila de Q con M, y el índice del más parecido."""
    Mz, sims, idx = normal(M), [], []
    for i in range(0, len(Q), lote):
        S = normal(Q[i:i + lote]) @ Mz.T
        idx.append(S.argmax(1))
        sims.append(S.max(1))
    return np.concatenate(sims), np.concatenate(idx)


def resumen_sim(nombre, s):
    fila = {"comparacion": nombre, "consultas": len(s), "sim_mediana": round(float(np.median(s)), 3),
            "sim_p99": round(float(np.percentile(s, 99)), 3), "sim_max": round(float(s.max()), 3)}
    for c in CORTES:
        fila[f"n_sim>={c}"] = int((s >= c).sum())
    return fila


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="splits\\milk10k_split_por_lesion.csv (una fila por imagen)")
    ap.add_argument("--milk", required=True, help="features DermLIP de MILK10K")
    ap.add_argument("--paquete", required=True)
    ap.add_argument("--externo", nargs="*", default=[], help="nombre=ruta.npz (ddi, fitz, midas, ddi2, pad)")
    ap.add_argument("--salida", default="salidas")
    a = ap.parse_args()
    out = Path(a.salida) / "auditoria"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    # ------------------------------------------------------------------ 1. MILK10K: conteos y partición
    img = pd.read_csv(a.csv)
    print(f"Columnas del CSV de MILK10K: {list(img.columns)}\n")
    img["maligna"] = img["dx"].isin(MALIGNOS).astype(int)
    les = img.drop_duplicates("lesion_id").copy()
    n_img = img.groupby("lesion_id").size()
    n_part = img.groupby("lesion_id")["split"].nunique()
    print(f"MILK10K (versión pública usada): {len(img)} imágenes, {len(les)} lesiones")
    print(f"  Imágenes por lesión: {n_img.value_counts().to_dict()}")
    print(f"  Lesiones con imágenes en dos particiones: {int((n_part > 1).sum())}  (debe ser 0)")
    col_pac = [c for c in img.columns if "patient" in c.lower() or "paciente" in c.lower()]
    if col_pac:
        c = col_pac[0]
        cruzan = img.groupby(c)["split"].nunique()
        print(f"  Identificador de paciente '{c}': {img[c].nunique()} pacientes; "
              f"pacientes con lesiones en dos particiones: {int((cruzan > 1).sum())}")
    else:
        print("  No hay identificador de paciente: la partición es por lesión y no se puede descartar que un "
              "paciente tenga lesiones en dos particiones (riesgo residual que se declara en el artículo).")

    filas = []
    for s in ["total", "train", "val", "test"]:
        d = les if s == "total" else les[les["split"] == s]
        fila = {"particion": s, "lesiones": len(d), "imagenes": int(img["lesion_id"].isin(d["lesion_id"]).sum()),
                "malignas": int(d["maligna"].sum())}
        for g in ["oscuro_0-1", "medio_2", "claro_3-5"]:
            fila[f"lesiones_{g}"] = int((d["tone_group"] == g).sum())
            fila[f"malignas_{g}"] = int(d.loc[d["tone_group"] == g, "maligna"].sum())
        filas.append(fila)
    conteos = pd.DataFrame(filas)
    print("\nConteos por partición (lesiones):")
    print(conteos.to_string(index=False))
    print("\nTono MILK10K (0 = muy oscuro ... 5 = muy claro) por partición:")
    print(pd.crosstab(les["skin_tone_class"], les["split"], margins=True).to_string())
    print("\nDiagnóstico por partición:")
    print(pd.crosstab(les["dx"], les["split"], margins=True).to_string())

    # ------------------------------------------------------------------ memoria del paquete congelado
    P = joblib.load(a.paquete)
    mem = set(map(str, P["lesion"]))
    ids = les.set_index(les["lesion_id"].astype(str))
    dev_ids = set(ids.index[ids["split"].isin(["train", "val"])])
    test_ids = set(ids.index[ids["split"] == "test"])
    print(f"\nMemoria de casos del paquete: {len(mem)} lesiones "
          f"({int(np.isin(P['dx'], MALIGNOS).sum())} malignas)")
    print(f"  = entrenamiento + validación: {mem == dev_ids}; lesiones de la prueba interna en la memoria: "
          f"{len(mem & test_ids)}  (debe ser 0)")
    conteos = pd.concat([conteos, pd.DataFrame([{"particion": "memoria (train+val)", "lesiones": len(mem),
                                                 "malignas": int(np.isin(P["dx"], MALIGNOS).sum())}])])

    # ------------------------------------------------------------------ 2. tipo de confirmación del diagnóstico
    col_conf = [c for c in img.columns if "confirm" in c.lower()]
    if col_conf:
        c = col_conf[0]
        les[c] = les[c].fillna("sin dato").astype(str)
        les["en_memoria"] = les["lesion_id"].astype(str).isin(mem)
        print(f"\nConfirmación del diagnóstico ('{c}') por partición:")
        print(pd.crosstab(les[c], les["split"], margins=True).to_string())
        print(f"\nEn la memoria de casos, por diagnóstico:")
        t = pd.crosstab(les.loc[les["en_memoria"], "dx"], les.loc[les["en_memoria"], c], margins=True)
        print(t.to_string())
        t.to_csv(out / "confirmacion_memoria.csv")
        histo = les[c].str.lower().str.contains("histo")
        print(f"\n  Memoria con confirmación histopatológica: {int((histo & les['en_memoria']).sum())} de "
              f"{int(les['en_memoria'].sum())} ({(histo[les['en_memoria']]).mean():.1%})")
        print("  Malignas de la memoria sin histopatología: "
              f"{int((~histo & les['en_memoria'] & (les['maligna'] == 1)).sum())}")
    else:
        print("\nNo encontré una columna de tipo de confirmación en el CSV. Revisa los archivos de metadatos de "
              "MILK10K (p. ej. MILK10k_Training_Supplement.csv) y dime cómo se llama la columna.")

    # ------------------------------------------------------------------ 3. pliegues y casi-duplicados en MILK10K
    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    X, y = m["X"][:, :D], m["dx"].astype(str)
    split, tono, lid = m["split"].astype(str), m["tone_group"].astype(str), m["lesion_id"].astype(str)
    dev = np.isin(split, ["train", "val"])
    Xd, yd, td, ld = X[dev], y[dev], tono[dev], lid[dev]
    strat = pd.Series(yd) + "|" + pd.Series(td)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    sims, pliegue, filas_p = [], np.full(len(yd), -1), []
    for k, (f_tr, f_te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, strat)):
        assert not set(ld[f_tr]) & set(ld[f_te]), "una lesión en memoria y consulta del mismo pliegue"
        pliegue[f_te] = k + 1
        s, _ = mas_parecido(Xd[f_te], Xd[f_tr])
        sims.append(s)
        filas_p.append({"pliegue": k + 1, "lesiones_ajuste_y_memoria": len(f_tr), "lesiones_consulta": len(f_te),
                        "malignas_consulta": int(np.isin(yd[f_te], MALIGNOS).sum()),
                        **{f"consulta_{g}": int((td[f_te] == g).sum()) for g in ["oscuro_0-1", "medio_2", "claro_3-5"]}})
    pl = pd.DataFrame(filas_p)
    print("\nPliegues fuera de pliegue (umbrales de BSA): ninguna lesión de consulta está en su memoria ni en el "
          "ajuste del clasificador.")
    print(pl.to_string(index=False))
    pl.to_csv(out / "pliegues_milk10k.csv", index=False)

    dup = [resumen_sim("MILK10K fuera de pliegue -> memoria del pliegue", np.concatenate(sims))]
    tr, va, te = split == "train", split == "val", split == "test"
    dup.append(resumen_sim("MILK10K validación -> entrenamiento", mas_parecido(X[va], X[tr])[0]))
    dup.append(resumen_sim("MILK10K prueba interna -> desarrollo", mas_parecido(X[te], X[dev])[0]))

    # ------------------------------------------------------------------ 3b. conjuntos externos vs memoria congelada
    detalle = []
    midas = None
    for e in a.externo:
        nombre, ruta = e.split("=", 1)
        z = np.load(ruta, allow_pickle=True)
        s, j = mas_parecido(z["X"], P["X"])
        dup.append(resumen_sim(f"{nombre} -> memoria congelada", s))
        clave = next((k for k in ("archivo", "foto", "img", "md5") if k in z.files), None)
        for i in np.where(s >= CORTES[0])[0]:
            detalle.append({"conjunto": nombre, "imagen": str(z[clave][i]) if clave else int(i),
                            "lesion_memoria": str(P["lesion"][j[i]]), "dx_memoria": str(P["dx"][j[i]]),
                            "similitud": round(float(s[i]), 4)})
        if nombre == "midas":
            midas = z
    dup = pd.DataFrame(dup)
    print("\nCasi-duplicados (similitud coseno con el caso más parecido):")
    print(dup.to_string(index=False))
    dup.to_csv(out / "casi_duplicados.csv", index=False)
    pd.DataFrame(detalle, columns=["conjunto", "imagen", "lesion_memoria", "dx_memoria", "similitud"]).to_csv(
        out / "casi_duplicados_detalle.csv", index=False)
    print(f"  Pares externos con similitud >= {CORTES[0]}: {len(detalle)} (detalle para revisarlos a ojo en "
          f"casi_duplicados_detalle.csv)")

    # ------------------------------------------------------------------ 4. MIDAS por fototipo, con "sin dato"
    if midas is not None:
        d = pd.DataFrame({k: midas[k].astype(str) for k in ("midas_distance", "maligna", "fototipo", "sitio",
                                                             "midas_record_id")})
        d = d[d["maligna"].astype(int) >= 0]
        for dist in ["6in", "1ft"]:
            x = d[d["midas_distance"] == dist]
            t = pd.crosstab(x["fototipo"], x["maligna"].astype(int).map({0: "benignas", 1: "malignas"}), margins=True,
                            margins_name="total")
            print(f"\nMRA-MIDAS '{dist}' por fototipo (imágenes; 'sin dato' = sin fototipo registrado):")
            print(t.to_string())
            t.to_csv(out / f"midas_{dist}_fototipo.csv")
        x = d[d["midas_distance"] == "6in"]
        sin_sitio = (x["sitio"].str.strip().isin(["", "nan"])).sum()
        print(f"  Sitio anatómico ausente en '6in': {int(sin_sitio)} de {len(x)} imágenes")

    # ------------------------------------------------------------------ 5. manifiesto para el repositorio
    img["modalidad"] = np.where(img["image_type"].astype(str).str.startswith("dermoscopic"), "dermatoscopica", "clinica")
    man = img.pivot(index="lesion_id", columns="modalidad", values="isic_id").add_prefix("isic_id_").reset_index()
    man = man.merge(les[["lesion_id", "split", "skin_tone_class", "tone_group", "dx", "maligna"]], on="lesion_id")
    man["pliegue_oof"] = man["lesion_id"].astype(str).map(dict(zip(ld, pliegue))).fillna(0).astype(int)
    man["en_memoria"] = man["lesion_id"].astype(str).isin(mem)
    man.to_csv(out / "manifiesto_milk10k.csv", index=False)
    conteos.to_csv(out / "conteos_milk10k.csv", index=False)
    print(f"\nManifiesto de la partición: {out / 'manifiesto_milk10k.csv'} ({len(man)} lesiones)")
    print(f"Todo en {out}")


if __name__ == "__main__":
    main()
