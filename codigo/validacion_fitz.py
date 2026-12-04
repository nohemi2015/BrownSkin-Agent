"""BrownSkin-Agent (BSA) - Validación externa en Fitzpatrick17k (neoplasias, todos los fototipos).

Fitzpatrick17k: 16,577 imágenes clínicas de atlas en línea, con fototipo de Fitzpatrick (1-6; -1 = sin dato)
y etiqueta en tres grupos. Aquí solo se usan las NEOPLASIAS (benign / malignant: 4,497 imágenes).
Se usa BSA SOLO CON IMAGEN CLÍNICA. Usa SOLO la carpeta de imágenes ORIGINALES (nombre = md5hash),
nunca subconjuntos ni versiones sintéticas.

Sin identificador de paciente y con duplicados conocidos: las imágenes casi idénticas
(similitud coseno > --umbral-duplicado) se agrupan y se tratan como un mismo "paciente"
para el bootstrap y para la validación cruzada de la memoria.

Análisis:
  neoplasias   todas las benignas y malignas
  comparables  malignas = melanoma (todas sus variantes), basocelular (todas), espinocelular;
               benignas = nevos, queratosis seborreica, dermatofibroma, granuloma piógeno.
               Excluye queratosis actínica (aquí etiquetada maligna), micosis fungoide y Kaposi.

Uso:
  python validacion_fitz.py extract --csv "Fitzpatrick17k\\fitzpatrick17k.csv" --images "Fitzpatrick17k\\Fitzpatrick17k dataset" --out feats_fitz_dinov2.npz
  python validacion_fitz.py evaluar --milk feats_dinov2.npz --fitz feats_fitz_dinov2.npz --ddi feats_ddi_dinov2.npz --out validacion_fitz
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from validacion_ddi import FST as FST_DDI
from validacion_ddi import MALIGNOS, Indice, logit, modelo, p_mal, umbral
from validacion_ddi2 import auc_pacientes

warnings.filterwarnings("ignore")
SEED = 42
TONO = {1: "claro_3-5", 2: "claro_3-5", 3: "medio_2", 4: "medio_2", 5: "oscuro_0-1", 6: "oscuro_0-1"}
ETIQ = {1: "I-II", 2: "I-II", 3: "III-IV", 4: "III-IV", 5: "V-VI", 6: "V-VI"}
MAL_COMP = ("melanoma", "superficial spreading melanoma", "malignant melanoma", "lentigo maligna",
            "basal cell carcinoma", "solid cystic basal cell carcinoma", "squamous cell carcinoma")
BEN_COMP = {"nevocytic nevus", "halo nevus", "congenital nevus", "becker nevus", "seborrheic keratosis",
            "dermatofibroma", "pyogenic granuloma", "granuloma pyogenic"}


def extract(a):
    import timm
    import torch
    from PIL import Image

    df = pd.read_csv(a.csv)
    df = df[df["three_partition_label"].isin(["benign", "malignant"])].reset_index(drop=True)
    paths = {}
    for p in Path(a.images).rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if p.stem in paths:
                raise SystemExit(f"Hay dos archivos con el mismo nombre ({p.stem}). Apunta --images a UNA sola carpeta de originales.")
            paths[p.stem] = p
    falta = sorted(set(df["md5hash"]) - set(paths))
    print(f"Neoplasias en el CSV: {len(df)} · encontradas: {len(df) - len(falta)} · faltan: {len(falta)}")
    if falta and not a.omitir_faltantes:
        raise SystemExit("Revisa --images, o vuelve a correr con --omitir-faltantes (algunas URL del dataset ya no existen).")
    df = df[~df["md5hash"].isin(falta)].reset_index(drop=True)
    model = timm.create_model(a.model, pretrained=True, num_classes=0).eval()
    for p in model.parameters():
        p.requires_grad = False
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    feats, malas = [], []
    with torch.no_grad():
        for i in range(0, len(df), a.batch):
            ids = df["md5hash"].iloc[i:i + a.batch].tolist()
            ims = []
            for n in ids:
                try:
                    ims.append(tf(Image.open(paths[n]).convert("RGB")))
                except Exception:
                    malas.append(n)
                    ims.append(None)
            ok = [x for x in ims if x is not None]
            f = model(torch.stack(ok).to(dev)).float().cpu().numpy() if ok else np.zeros((0, 1))
            it = iter(f)
            feats += [next(it) if x is not None else None for x in ims]
            if (i // a.batch) % 20 == 0:
                print(f"  {min(i + a.batch, len(df))}/{len(df)}")
    keep = [k for k, f in enumerate(feats) if f is not None]
    if malas:
        print(f"{len(malas)} imágenes no se pudieron abrir y se excluyen: {malas[:5]}")
    df = df.iloc[keep].reset_index(drop=True)
    X = np.stack([feats[k] for k in keep])
    np.savez_compressed(a.out, X=X, model=a.model, md5=df["md5hash"].to_numpy(), fst=df["fitzpatrick_scale"].astype(int).to_numpy(),
                        label=df["label"].to_numpy(), malignant=(df["three_partition_label"] == "malignant").astype(int).to_numpy())
    print(f"Guardado {a.out}: {X.shape}")


def grupos_duplicados(X, umbral_sim):
    """Componentes conexas de imágenes con similitud > umbral (union-find)."""
    Z = X / np.linalg.norm(X, axis=1, keepdims=True)
    padre = np.arange(len(Z))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for i0 in range(0, len(Z), 1000):
        S = Z[i0:i0 + 1000] @ Z.T
        for a_, b_ in zip(*np.where(S > umbral_sim)):
            a_ += i0
            if a_ < b_:
                ra, rb = raiz(a_), raiz(b_)
                if ra != rb:
                    padre[rb] = ra
    return np.array([raiz(i) for i in range(len(Z))])


def evaluar(a):
    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    X, y, split, tono = m["X"][:, :D], m["dx"].astype(str), m["split"].astype(str), m["tone_group"].astype(str)
    tr, va = split == "train", split == "val"
    dev = tr | va
    C = min(a.Cs, key=lambda c: log_loss(y[va], modelo(c).fit(X[tr], y[tr]).predict_proba(X[va]), labels=sorted(set(y[tr]))))
    Xm, ymm, tm = X[dev], np.isin(y[dev], MALIGNOS).astype(int), tono[dev]
    print(f"BSA-clínico ({D} dims), C = {C}")

    strat = pd.Series(y[dev]) + "|" + pd.Series(tm)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    oc, ok = np.zeros(dev.sum()), np.zeros(dev.sum())
    for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xm, strat):
        oc[f_te] = p_mal(modelo(C).fit(Xm[f_tr], y[dev][f_tr]), Xm[f_te])
        ok[f_te] = Indice(Xm[f_tr], ymm[f_tr], tm[f_tr]).p(Xm[f_te], tm[f_te])
    om = 1 / (1 + np.exp(-(logit(oc) + logit(ok)) / 2))
    t_glob = umbral(om, ymm, 0.95)
    t_tono = {g: umbral(om[tm == g], ymm[tm == g], 0.95) for g in set(TONO.values())}

    e = np.load(a.fitz, allow_pickle=True)
    Xe, ye, fz, lab = e["X"], e["malignant"].astype(int), e["fst"].astype(int), e["label"].astype(str)
    te = np.array([TONO.get(f, "desconocido") for f in fz])
    et = np.array([ETIQ.get(f, "sin dato") for f in fz])
    grp = grupos_duplicados(Xe, a.umbral_duplicado)
    n_dup = len(ye) - len(np.unique(grp))
    print(f"Imágenes {len(ye)} · malignas {ye.sum()} · grupos de casi-duplicados: {len(np.unique(grp))} "
          f"({n_dup} imágenes caen en un grupo con otra, similitud > {a.umbral_duplicado})")
    comp = np.array([(ye[i] == 1 and lab[i] in MAL_COMP) or (ye[i] == 0 and lab[i] in BEN_COMP) for i in range(len(ye))])
    subs = {"neoplasias": np.ones(len(ye), bool), "comparables": comp}

    p_clf = p_mal(modelo(C).fit(Xm, y[dev]), Xe)
    p_evi = Indice(Xm, ymm, tm).p(Xe, te)
    p_com = 1 / (1 + np.exp(-(logit(p_clf) + logit(p_evi)) / 2))
    thr = np.array([t_tono.get(g, t_glob) for g in te])

    filas = []
    for an, sel in subs.items():
        for f in ["todos", "I-II", "III-IV", "V-VI"]:
            mm = sel & (fz > 0) & (np.ones(len(ye), bool) if f == "todos" else et == f)
            yy = ye[mm]
            fila = {"analisis": an, "fototipo": f, "imagenes": int(mm.sum()), "grupos": int(len(np.unique(grp[mm]))), "malignas": int(yy.sum())}
            for k, p in [("clasificador", p_clf), ("evidencia", p_evi), ("combinada", p_com)]:
                fila[f"AUROC_{k}"], fila[f"IC95_{k}"] = auc_pacientes(yy, p[mm], grp[mm])
            for nombre, t in [("global_95", np.full(mm.sum(), t_glob)), ("por_tono_95", thr[mm])]:
                flag = p_com[mm] >= t
                fila[f"sens_{nombre}"] = round(float(flag[yy == 1].mean()), 3)
                fila[f"espec_{nombre}"] = round(float(1 - flag[yy == 0].mean()), 3)
            filas.append(fila)
    directa = pd.DataFrame(filas)

    pdx = pd.DataFrame({"diagnostico": lab, "maligna": ye, "fototipo": et, "p_combinada": p_com, "marcada": p_com >= t_glob})
    pdx = pdx[pdx["fototipo"].isin(["I-II", "V-VI"])]
    por_dx = pdx.groupby(["diagnostico", "maligna", "fototipo"]).agg(n=("p_combinada", "size"), p_combinada=("p_combinada", "mean"),
                                                                     pct_marcada=("marcada", "mean")).round(3).reset_index()
    por_dx = por_dx[por_dx["n"] >= 10].pivot_table(index=["diagnostico", "maligna"], columns="fototipo",
                                                     values=["n", "p_combinada", "pct_marcada"]).round(3)

    # Memoria adaptable, CV agrupada por casi-duplicados
    extra = None
    if a.ddi:
        d1 = np.load(a.ddi, allow_pickle=True)
        extra = (d1["X"], d1["malignant"].astype(int), np.array([FST_DDI[f][1] for f in d1["fst"].astype(int)]))
    configs = ["milk", "milk+fitz", "solo_fitz"] + (["milk+ddi"] if extra else [])
    estr = pd.Series(et).astype(str) + "|" + pd.Series(ye).astype(str)
    res = []
    for rep in range(a.repeticiones):
        P = {c: np.zeros(len(ye)) for c in configs}
        for f_tr, f_te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(Xe, estr, groups=grp):
            mem = {"milk": (Xm, ymm, tm),
                   "milk+fitz": (np.vstack([Xm, Xe[f_tr]]), np.r_[ymm, ye[f_tr]], np.r_[tm, te[f_tr]]),
                   "solo_fitz": (Xe[f_tr], ye[f_tr], te[f_tr])}
            if extra:
                mem["milk+ddi"] = (np.vstack([Xm, extra[0]]), np.r_[ymm, extra[1]], np.r_[tm, extra[2]])
            for c, (Xi, yi, ti) in mem.items():
                P[c][f_te] = Indice(Xi, yi, ti).p(Xe[f_te], te[f_te])
        for c in configs:
            pm = 1 / (1 + np.exp(-(logit(p_clf) + logit(P[c])) / 2))
            for an, sel in subs.items():
                for f in ["todos", "I-II", "III-IV", "V-VI"]:
                    mm = sel & (fz > 0) & (np.ones(len(ye), bool) if f == "todos" else et == f)
                    yy = ye[mm]
                    res.append({"repeticion": rep, "memoria": c, "analisis": an, "fototipo": f, "imagenes": int(mm.sum()),
                                "malignas": int(yy.sum()), "AUROC_evidencia": roc_auc_score(yy, P[c][mm]),
                                "AUROC_combinada": roc_auc_score(yy, pm[mm])})
    r = pd.DataFrame(res)
    memoria = r.groupby(["memoria", "analisis", "fototipo", "imagenes", "malignas"], sort=False)[
        ["AUROC_evidencia", "AUROC_combinada"]].agg(["mean", "std"])
    memoria.columns = [f"{x}_{s}" for x, s in memoria.columns]
    memoria = memoria.reset_index().round(3)

    Z = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True)
    estilo = {"similitud_mediana_con_MILK10k": round(float(np.median((Z(Xe) @ Z(Xm).T).max(1))), 3)}
    if extra:
        estilo["similitud_mediana_con_DDI"] = round(float(np.median((Z(Xe) @ Z(extra[0]).T).max(1))), 3)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    directa.to_csv(out / "fitz_directa.csv", index=False)
    por_dx.to_csv(out / "fitz_por_diagnostico.csv")
    memoria.to_csv(out / "fitz_memoria.csv", index=False)
    pd.DataFrame({"md5": e["md5"], "fst": fz, "label": lab, "malignant": ye, "comparable": comp, "grupo_duplicado": grp,
                  "p_clasificador": p_clf.round(4), "p_evidencia": p_evi.round(4), "p_combinada": p_com.round(4)}
                 ).to_csv(out / "fitz_predicciones.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n(a) Validación directa (IC95 por bootstrap de grupos de casi-duplicados):")
    print(directa[["analisis", "fototipo", "imagenes", "grupos", "malignas", "AUROC_clasificador", "AUROC_evidencia",
                   "AUROC_combinada", "IC95_combinada"]].to_string(index=False))
    print("\nSensibilidad / especificidad de la combinada con umbrales de MILK10k:")
    print(directa[["analisis", "fototipo", "sens_global_95", "espec_global_95", "sens_por_tono_95", "espec_por_tono_95"]].to_string(index=False))
    print("\nPor diagnóstico, I-II frente a V-VI (n >= 10):")
    print(por_dx.to_string())
    print(f"\n(b) Memoria adaptable (CV agrupada por casi-duplicados, {a.repeticiones} repeticiones):")
    print(memoria[["memoria", "analisis", "fototipo", "imagenes", "malignas", "AUROC_evidencia_mean", "AUROC_combinada_mean"]].to_string(index=False))
    print("\nEstilo de imagen:", estilo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("extract")
    x.add_argument("--csv", required=True)
    x.add_argument("--images", required=True)
    x.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
    x.add_argument("--batch", type=int, default=32)
    x.add_argument("--out", default="feats_fitz_dinov2.npz")
    x.add_argument("--omitir-faltantes", action="store_true")
    v = sub.add_parser("evaluar")
    v.add_argument("--milk", required=True)
    v.add_argument("--fitz", required=True)
    v.add_argument("--ddi", default=None)
    v.add_argument("--Cs", type=float, nargs="+", default=[0.001, 0.003, 0.01, 0.03])
    v.add_argument("--umbral-duplicado", type=float, default=0.95)
    v.add_argument("--repeticiones", type=int, default=5)
    v.add_argument("--out", default="validacion_fitz")
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else evaluar(a)


if __name__ == "__main__":
    main()
