"""BrownSkin-Agent (BSA) - Validación externa en PAD-UFES-20 (Brasil, fotos de celular).

PAD-UFES-20: 2,298 fotos clínicas de celular de 1,641 lesiones y 1,373 pacientes. Seis diagnósticos,
todos con equivalente en MILK10k: malignas BCC, SCC, MEL; benignas ACK, NEV, SEK.
Se usa BSA SOLO CON IMAGEN CLÍNICA.

ADVERTENCIA DE DISEÑO: el fototipo falta en 804 fotos, todas benignas (sin biopsia). Por eso:
  - el análisis por fototipo se reporta solo como descriptivo; no compara fototipos entre sí,
  - el análisis principal es global y por diagnóstico,
  - en las fotos sin fototipo la evidencia busca vecinos sin restricción de tono y se usa el umbral global.

Pasos:
  1) extract : embeddings DINOv2 (busca cada img_id en cualquier subcarpeta, p. ej. imgs_part_1..3)
  2) evaluar : (a) validación directa con umbrales de MILK10k; IC95 por bootstrap de pacientes
               (b) memoria adaptable con validación cruzada AGRUPADA POR PACIENTE
               Análisis: todas · solo biopsiadas (etiqueta confirmada por histopatología)

Uso:
  python validacion_pad.py extract --csv "6. PAD-UFES-20\\metadata.csv" --images "6. PAD-UFES-20" --out feats_pad_dinov2.npz
  python validacion_pad.py evaluar --milk feats_dinov2.npz --pad feats_pad_dinov2.npz --ddi feats_ddi_dinov2.npz --out validacion_pad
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
MAL_PAD = {"BCC", "SCC", "MEL"}
TONO = {1: "claro_3-5", 2: "claro_3-5", 3: "medio_2", 4: "medio_2", 5: "oscuro_0-1", 6: "oscuro_0-1"}
ETIQ = {1: "I-II", 2: "I-II", 3: "III-IV", 4: "III-IV", 5: "V-VI", 6: "V-VI"}


def extract(a):
    import timm
    import torch
    from PIL import Image

    df = pd.read_csv(a.csv)
    paths = {p.name: p for p in Path(a.images).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    falta = sorted(set(df["img_id"]) - set(paths))
    if falta:
        print(f"No se encontraron {len(falta)} imágenes: {falta[:10]}")
        if not a.omitir_faltantes:
            raise SystemExit("Revisa --images, o vuelve a correr con --omitir-faltantes.")
        df = df[~df["img_id"].isin(falta)].reset_index(drop=True)
    model = timm.create_model(a.model, pretrained=True, num_classes=0).eval()
    for p in model.parameters():
        p.requires_grad = False
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    feats = []
    with torch.no_grad():
        for i in range(0, len(df), a.batch):
            ids = df["img_id"].iloc[i:i + a.batch]
            x = torch.stack([tf(Image.open(paths[n]).convert("RGB")) for n in ids]).to(dev)
            feats.append(model(x).float().cpu().numpy())
            if (i // a.batch) % 10 == 0:
                print(f"  {min(i + a.batch, len(df))}/{len(df)}")
    X = np.concatenate(feats)
    np.savez_compressed(a.out, X=X, model=a.model, img=df["img_id"].to_numpy(), paciente=df["patient_id"].to_numpy(),
                        lesion=df["lesion_id"].to_numpy(), fitz=df["fitspatrick"].fillna(0).astype(int).to_numpy(),
                        dx=df["diagnostic"].to_numpy(), malignant=df["diagnostic"].isin(MAL_PAD).astype(int).to_numpy(),
                        biopsia=df["biopsed"].astype(bool).to_numpy())
    print(f"Guardado {a.out}: {X.shape}")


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

    e = np.load(a.pad, allow_pickle=True)
    Xe, ye, fz, pac, dx, bio = e["X"], e["malignant"].astype(int), e["fitz"].astype(int), e["paciente"], e["dx"].astype(str), e["biopsia"]
    te = np.array([TONO.get(f, "desconocido") for f in fz])  # "desconocido": vecinos sin restricción de tono
    et = np.array([ETIQ.get(f, "sin dato") for f in fz])
    print(f"Fotos {len(ye)} · pacientes {len(np.unique(pac))} · malignas {ye.sum()} · sin fototipo {int((fz == 0).sum())} "
          f"(malignas entre ellas: {int(ye[fz == 0].sum())})")

    p_clf = p_mal(modelo(C).fit(Xm, y[dev]), Xe)
    p_evi = Indice(Xm, ymm, tm).p(Xe, te)
    p_com = 1 / (1 + np.exp(-(logit(p_clf) + logit(p_evi)) / 2))
    thr = np.array([t_tono.get(g, t_glob) for g in te])

    subs = {"todas": np.ones(len(ye), bool), "biopsiadas": bio}
    filas = []
    for an, sel in subs.items():
        for f in ["todos", "I-II", "III-IV", "V-VI", "sin dato"]:
            mm = sel & (np.ones(len(ye), bool) if f == "todos" else et == f)
            if mm.sum() == 0:
                continue
            yy = ye[mm]
            fila = {"analisis": an, "fototipo": f, "fotos": int(mm.sum()), "pacientes": int(len(np.unique(pac[mm]))),
                    "malignas": int(yy.sum())}
            for k, p in [("clasificador", p_clf), ("evidencia", p_evi), ("combinada", p_com)]:
                fila[f"AUROC_{k}"], fila[f"IC95_{k}"] = auc_pacientes(yy, p[mm], pac[mm])
            for nombre, t in [("global_95", np.full(mm.sum(), t_glob)), ("por_tono_95", thr[mm])]:
                flag = p_com[mm] >= t
                fila[f"sens_{nombre}"] = round(float(flag[yy == 1].mean()), 3) if yy.any() else None
                fila[f"espec_{nombre}"] = round(float(1 - flag[yy == 0].mean()), 3) if (yy == 0).any() else None
            filas.append(fila)
    directa = pd.DataFrame(filas)

    # Por diagnóstico: probabilidad media y sensibilidad/especificidad con umbral global de MILK10k
    pdx = pd.DataFrame({"dx": dx, "maligna": ye, "p_clasificador": p_clf, "p_evidencia": p_evi, "p_combinada": p_com,
                        "marcada": p_com >= t_glob})
    por_dx = pdx.groupby(["dx", "maligna"]).agg(fotos=("dx", "size"), p_clasificador=("p_clasificador", "mean"),
                                                 p_evidencia=("p_evidencia", "mean"), p_combinada=("p_combinada", "mean"),
                                                 pct_marcada_maligna=("marcada", "mean")).round(3).reset_index()

    # (b) Memoria adaptable, CV agrupada por paciente
    extra = None
    if a.ddi:
        d1 = np.load(a.ddi, allow_pickle=True)
        extra = (d1["X"], d1["malignant"].astype(int), np.array([FST_DDI[f][1] for f in d1["fst"].astype(int)]))
    configs = ["milk", "milk+pad", "solo_pad"] + (["milk+ddi"] if extra else [])
    estr = pd.Series(dx)
    # En PAD el fototipo falta justo en las benignas: restringir por tono filtraría la etiqueta.
    # En la memoria, todas las fotos de PAD (consultas y casos guardados) se tratan como tono desconocido.
    te = np.full(len(ye), "desconocido", dtype=object)
    res = []
    for rep in range(a.repeticiones):
        P = {c: np.zeros(len(ye)) for c in configs}
        for f_tr, f_te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(Xe, estr, groups=pac):
            mem = {"milk": (Xm, ymm, tm),
                   "milk+pad": (np.vstack([Xm, Xe[f_tr]]), np.r_[ymm, ye[f_tr]], np.r_[tm, te[f_tr]]),
                   "solo_pad": (Xe[f_tr], ye[f_tr], te[f_tr])}
            if extra:
                mem["milk+ddi"] = (np.vstack([Xm, extra[0]]), np.r_[ymm, extra[1]], np.r_[tm, extra[2]])
            for c, (Xi, yi, ti) in mem.items():
                P[c][f_te] = Indice(Xi, yi, ti).p(Xe[f_te], te[f_te])
        for c in configs:
            pm = 1 / (1 + np.exp(-(logit(p_clf) + logit(P[c])) / 2))
            for an, sel in subs.items():
                yy = ye[sel]
                res.append({"repeticion": rep, "memoria": c, "analisis": an, "fotos": int(sel.sum()), "malignas": int(yy.sum()),
                            "AUROC_evidencia": roc_auc_score(yy, P[c][sel]), "AUROC_combinada": roc_auc_score(yy, pm[sel])})
    r = pd.DataFrame(res)
    memoria = r.groupby(["memoria", "analisis", "fotos", "malignas"], sort=False)[["AUROC_evidencia", "AUROC_combinada"]].agg(["mean", "std"])
    memoria.columns = [f"{x}_{s}" for x, s in memoria.columns]
    memoria = memoria.reset_index().round(3)

    # Estilo de imagen
    Z = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True)
    estilo = {"similitud_mediana_con_MILK10k": round(float(np.median((Z(Xe) @ Z(Xm).T).max(1))), 3)}
    if extra:
        estilo["similitud_mediana_con_DDI"] = round(float(np.median((Z(Xe) @ Z(extra[0]).T).max(1))), 3)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    directa.to_csv(out / "pad_directa.csv", index=False)
    por_dx.to_csv(out / "pad_por_diagnostico.csv", index=False)
    memoria.to_csv(out / "pad_memoria.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n(a) Validación directa (IC95 por bootstrap de pacientes). Por fototipo: SOLO DESCRIPTIVO, ver advertencia.")
    print(directa[["analisis", "fototipo", "fotos", "pacientes", "malignas", "AUROC_clasificador", "AUROC_evidencia",
                   "AUROC_combinada", "IC95_combinada"]].to_string(index=False))
    print("\nSensibilidad / especificidad de la combinada con umbrales de MILK10k:")
    print(directa[["analisis", "fototipo", "sens_global_95", "espec_global_95", "sens_por_tono_95", "espec_por_tono_95"]].to_string(index=False))
    print("\nPor diagnóstico (umbral global de MILK10k):")
    print(por_dx.to_string(index=False))
    print(f"\n(b) Memoria adaptable (CV agrupada por paciente, {a.repeticiones} repeticiones; vecinos sin restricción de tono):")
    print(memoria[["memoria", "analisis", "fotos", "malignas", "AUROC_evidencia_mean", "AUROC_combinada_mean"]].to_string(index=False))
    print("\nEstilo de imagen:", estilo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("extract")
    x.add_argument("--csv", required=True)
    x.add_argument("--images", required=True)
    x.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
    x.add_argument("--batch", type=int, default=32)
    x.add_argument("--out", default="feats_pad_dinov2.npz")
    x.add_argument("--omitir-faltantes", action="store_true")
    v = sub.add_parser("evaluar")
    v.add_argument("--milk", required=True)
    v.add_argument("--pad", required=True)
    v.add_argument("--ddi", default=None)
    v.add_argument("--Cs", type=float, nargs="+", default=[0.001, 0.003, 0.01, 0.03])
    v.add_argument("--repeticiones", type=int, default=5)
    v.add_argument("--out", default="validacion_pad")
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else evaluar(a)


if __name__ == "__main__":
    main()
