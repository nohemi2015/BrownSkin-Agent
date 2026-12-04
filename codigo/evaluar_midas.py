"""Prueba final de BrownSkin-Agent en MRA-MIDAS (Stanford), con BSA CONGELADO. Se corre una sola vez.

PLAN DEFINIDO ANTES DE VER RESULTADOS (no cambiar después de correr `evaluar`):
- Imágenes: fotos clínicas a 15 cm (midas_distance = "6in"), análisis principal. Secundario: a 30 cm ("1ft").
  Las dermatoscópicas no se usan con BSA-clínico (se reservan para un análisis aparte).
- Etiqueta (definiciones del artículo de MIDAS):
    maligna  = malignant- bcc / melanoma / scc / sccis / other
    benigna  = benign-* y actinic keratosis ("malignant- ak"; el artículo de MIDAS y MILK10k la cuentan benigna)
    excluidas= sin patología, "other- melanocytic lesion, possible re-excision", "melanocytic tumor, possible
               re-excision", "other- non-neoplastic", valor "0".
  Sensibilidad: repetir excluyendo la queratosis actínica.
- Tono: Fitzpatrick I-II -> claro_3-5, III-IV -> medio_2, V-VI -> oscuro_0-1, sin dato -> desconocido.
- Sitio anatómico: midas_location (activa la regla acral si es palma, planta, uña o talón).
- Sistemas: BSA congelado (paquete indicado) y PanDerm zero-shot (umbral por tono de MILK10k).
- Métricas por fototipo (todos, I-II, III-IV, V-VI): sensibilidad, especificidad, tasa de referencia,
  malignas perdidas, AUROC; IC95 por bootstrap de pacientes (midas_record_id), 2000 repeticiones.
  V-VI tiene pocas lesiones: se describe caso por caso, sin conclusiones estadísticas.

Uso (cmd, desde C:\\proyecto_agentes):
  1) python codigo\\evaluar_midas.py extraer --csv MIDAS\\release_midas.csv --imagenes MIDAS\\imagenes --openclip-src Derm1M\\Derm1M-main\\src --out features\\feats_midas_dermlip.npz
  2) python codigo\\evaluar_midas.py evaluar --npz features\\feats_midas_dermlip.npz --paquete modelos\\bsa_dermlip_r.joblib --zeroshot modelos\\texto_dermlip.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MALIGNAS = ("malignant- bcc", "malignant- melanoma", "malignant- scc", "malignant- sccis", "malignant- other")
BENIGNAS = ("benign-melanocytic nevus", "benign-other", "benign-seborrheic keratosis", "benign-dermatofibroma",
            "benign-hemangioma", "benign-fibrous papule", "malignant- ak")
TONO = {"i": "claro_3-5", "ii": "claro_3-5", "iii": "medio_2", "iv": "medio_2", "v": "oscuro_0-1", "vi": "oscuro_0-1"}
FOTOTIPO = {"i": "I-II", "ii": "I-II", "iii": "III-IV", "iv": "III-IV", "v": "V-VI", "vi": "V-VI"}


def preparar_tabla(csv):
    d = pd.read_csv(csv)
    path = d["midas_path"].astype(str).str.strip().str.lower()
    d["maligna"] = np.where(path.isin(MALIGNAS), 1, np.where(path.isin(BENIGNAS), 0, -1))
    d["es_ak"] = path.eq("malignant- ak")
    fst = d["midas_fitzpatrick"].astype(str).str.strip().str.lower().str.split().str[0]
    d["tono"] = fst.map(TONO).fillna("desconocido")
    d["fototipo"] = fst.map(FOTOTIPO).fillna("sin dato")
    d["sitio"] = d["midas_location"].fillna("").astype(str)
    d["archivo"] = d["midas_file_name"].astype(str).str.strip()
    return d


# ---------------------------------------------------------------------------------------- extraer
def extraer(a):
    from extraer_fm import cargar_modelo, extraer as extraer_lote
    d = preparar_tabla(a.csv)
    d = d[d["midas_distance"].isin(["6in", "1ft", "dscope"])].reset_index(drop=True)
    # Emparejar por nombre sin extensión y sin mayúsculas (.jpg/.jpeg/.JPG pueden diferir entre CSV y disco)
    en_disco = [p for p in Path(a.imagenes).rglob("*") if p.is_file()]
    # Algunas imágenes vienen en Redivis solo como "<nombre>_cropped.jpg": se usan si falta la original
    rutas = {p.stem.lower().removesuffix("_cropped"): p for p in en_disco if p.stem.lower().endswith("_cropped")}
    rutas.update({p.stem.lower(): p for p in en_disco if not p.stem.lower().endswith("_cropped")})
    clave = d["archivo"].map(lambda f: Path(f).stem.lower())
    falta = d.loc[~clave.isin(rutas), "archivo"].tolist()
    if falta:
        usadas = set(clave)
        sobran = [p.name for p in en_disco if p.stem.lower().removesuffix("_cropped") not in usadas]
        print(f"Aviso: faltan {len(falta)} imágenes (ej. {falta[:3]}); se omiten.")
        print(f"  Archivos en disco que no están en el CSV de fotos usadas: {len(sobran)} (ej. {sobran[:5]})")
    d = d[clave.isin(rutas)].reset_index(drop=True)
    d["ruta"] = [rutas[Path(f).stem.lower()] for f in d["archivo"]]
    n_rec = sum(r.stem.lower().endswith("_cropped") for r in d["ruta"])
    print(f"Imágenes emparejadas: {len(d)} (de ellas {n_rec} en versión _cropped)")
    model, preprocess, dev = cargar_modelo(a.modelo, a.openclip_src)
    X = extraer_lote(model, preprocess, dev, list(d["ruta"]), a.lote)
    cols = ["archivo", "midas_record_id", "midas_distance", "maligna", "es_ak", "tono", "fototipo", "sitio", "midas_path"]
    np.savez_compressed(a.out, X=X, model=f"openclip:{a.modelo}", **{c: d[c].astype(str).to_numpy() for c in cols})
    print(f"Guardado {a.out}: {X.shape[0]} imágenes x {X.shape[1]} dims")


# ---------------------------------------------------------------------------------------- evaluar
def bootstrap_auc(y, s, grupos, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    ug = np.unique(grupos)
    idx = {g: np.where(grupos == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        sel = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if 0 < y[sel].sum() < len(sel):
            vals.append(roc_auc_score(y[sel], s[sel]))
    return np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)


def tabla_metricas(df, col_s, col_r, sistema):
    filas = []
    for f in ["todos", "I-II", "III-IV", "V-VI"]:
        d = df if f == "todos" else df[df["fototipo"] == f]
        y, s, r = d["y"].to_numpy(), d[col_s].to_numpy(float), d[col_r].to_numpy(bool)
        auc = roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
        lo, hi = bootstrap_auc(y, s, d["paciente"].to_numpy()) if len(d) >= 30 and 0 < y.sum() < len(y) else (np.nan, np.nan)
        filas.append({"sistema": sistema, "fototipo": f, "imagenes": len(d), "pacientes": d["paciente"].nunique(),
                      "malignas": int(y.sum()),
                      "sensibilidad": round(float(r[y == 1].mean()), 3) if y.sum() else None,
                      "especificidad": round(float(1 - r[y == 0].mean()), 3) if (y == 0).any() else None,
                      "refiere": round(float(r.mean()), 3) if len(d) else None,
                      "malignas_perdidas": int(((y == 1) & ~r).sum()),
                      "AUROC": round(auc, 3) if auc == auc else None,
                      "IC95": f"[{lo:.3f}, {hi:.3f}]" if lo == lo else ""})
    return filas


def evaluar(a):
    import joblib
    from bsa_agente import analizar, puntaje_zeroshot
    from validacion_ddi import umbral
    e = np.load(a.npz, allow_pickle=True)
    P = joblib.load(a.paquete)
    if e["X"].shape[1] != P["dims"]:
        raise SystemExit("Las features no son del mismo modelo que el paquete de BSA.")
    df = pd.DataFrame({k: e[k] for k in e.files if k not in ("X", "model")})
    df["y"] = df["maligna"].astype(int)
    df["paciente"] = df["midas_record_id"]
    sel = (df["midas_distance"] == a.distancia) & (df["y"] >= 0)
    if a.sin_ak:
        sel &= df["es_ak"] != "True"
    X, df = e["X"][sel.to_numpy()], df[sel].reset_index(drop=True)
    print(f"MIDAS, fotos clínicas '{a.distancia}'{' sin queratosis actínica' if a.sin_ak else ''}: "
          f"{len(df)} imágenes, {df['paciente'].nunique()} pacientes, {df['y'].sum()} malignas")
    print(df.groupby("fototipo")["y"].agg(imagenes="size", malignas="sum").to_string())

    H = [analizar(P, X[i], df.at[i, "tono"], df.at[i, "sitio"]) for i in range(len(df))]
    df["p_bsa"] = [h["combinada"] for h in H]
    df["referir_bsa"] = [h["verificador"]["referir"] for h in H]
    df["motivo"] = [h["verificador"]["motivo"] for h in H]
    df["fuera_dominio"] = [any(t.startswith("La imagen se parece poco") for t in h["verificador"]["alertas"]) for h in H]
    filas = tabla_metricas(df, "p_bsa", "referir_bsa", "BSA")

    if a.zeroshot:  # PanDerm zero-shot con umbral por tono de MILK10k (igual que en baselines.py)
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
        filas += tabla_metricas(df, "p_zs", "referir_zs", "PanDerm zero-shot")

    out = Path(a.salida) / f"midas_{a.distancia}{'_sinAK' if a.sin_ak else ''}_{Path(a.paquete).stem}"
    out.mkdir(parents=True, exist_ok=True)
    m = pd.DataFrame(filas)
    m.to_csv(out / "metricas.csv", index=False)
    df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore").to_csv(out / "decisiones.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n" + m.to_string(index=False))
    perdidas = df[(df["y"] == 1) & ~df["referir_bsa"]]
    print(f"\nMalignas que BSA no refirió ({len(perdidas)}):")
    print(perdidas[["archivo", "midas_path", "fototipo", "sitio", "p_bsa"]].to_string(index=False))
    oscura = df[df["fototipo"] == "V-VI"]
    if len(oscura):
        print("\nPiel V-VI, caso por caso (descriptivo):")
        print(oscura[["archivo", "midas_path", "sitio", "p_bsa", "referir_bsa", "motivo"]].to_string(index=False))
    print(f"\nResultados en {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("extraer")
    x.add_argument("--csv", required=True)
    x.add_argument("--imagenes", required=True)
    x.add_argument("--openclip-src", required=True)
    x.add_argument("--modelo", default="hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256")
    x.add_argument("--lote", type=int, default=64)
    x.add_argument("--out", required=True)
    v = sub.add_parser("evaluar")
    v.add_argument("--npz", required=True)
    v.add_argument("--paquete", required=True)
    v.add_argument("--zeroshot", default=None)
    v.add_argument("--milk", default="features/feats_milk_dermlip.npz")
    v.add_argument("--sens-zs", type=float, default=0.99)
    v.add_argument("--distancia", default="6in", choices=["6in", "1ft"])
    v.add_argument("--sin-ak", action="store_true")
    v.add_argument("--salida", default="salidas")
    a = ap.parse_args()
    {"extraer": extraer, "evaluar": evaluar}[a.cmd](a)


if __name__ == "__main__":
    main()
