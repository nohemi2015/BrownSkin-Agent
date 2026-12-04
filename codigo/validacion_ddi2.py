"""BrownSkin-Agent (BSA) - Validación externa en DDI-2 (pacientes asiáticos, Stanford).

DDI-2: 665 fotos CLÍNICAS de 550 pacientes, con fototipo de Fitzpatrick (mayoría III-IV),
benigno/maligno confirmado e identificador de paciente. Se usa BSA SOLO CON IMAGEN CLÍNICA.

Pasos:
  1) extract : embeddings DINOv2 de las fotos (busca cada photo_id en cualquier subcarpeta,
               con cualquier extensión de imagen)
  2) evaluar : (a) validación directa: BSA-clínico entrenado con MILK10k, aplicado sin reajustes
               (b) memoria adaptable: casos de DDI-2 en la memoria del agente de Evidencia,
                   con validación cruzada AGRUPADA POR PACIENTE (sin fuga entre fotos de un paciente)
               Intervalos de confianza por bootstrap de PACIENTES.

Fototipo: 2 -> I-II (claro_3-5) · 3, "3, 4", 4 -> III-IV (medio_2) · 5 -> V-VI (oscuro_0-1).
Análisis: todas · comparables (melanoma, basocelular, espinocelular vs benignas con equivalente
en MILK10k) · tumoraciones (presentación "growth": excluye dermatosis, úlceras y uñas).

Uso:
  python validacion_ddi2.py extract --xlsx "DDI2 dataset\\final_DDI2_Asian_spreadsheet.xlsx" --images "DDI2 dataset" --out feats_ddi2_dinov2.npz
  python validacion_ddi2.py evaluar --milk feats_dinov2.npz --ddi2 feats_ddi2_dinov2.npz --out validacion_ddi2
  (opcional) --ddi feats_ddi_dinov2.npz agrega la memoria "MILK10k + DDI" para ver si casos de DDI ayudan en DDI-2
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

warnings.filterwarnings("ignore")
SEED = 42
GRUPO = {"I-II": "claro_3-5", "III-IV": "medio_2", "V-VI": "oscuro_0-1"}
MALIGNAS_COMP = ("squamous cell carcinoma", "basal cell carcinoma", "melanoma")
BENIGNAS_COMP = {
    "benign nevus", "benign keratosis", "inflamed benign keratosis", "nevus with atypia", "dermatofibroma",
    "actinic keratosis", "blue nevus", "pyogenic granuloma", "benign acral nevus", "angioma", "solar lentigo",
    "inflamed nevus with atypia", "acral nevus with atypia", "irritated benign nevus", "angiokeratoma", "hemangioma",
    "conventional and blue nevus", "inflamed solar lentigo", "inverted follicular keratosis", "inflamed benign nevus",
    "clear cell acanthoma", "spindle cell nevus (reed nevus)", "arteriovenous hemangioma", "capillary hemangioma",
    "cavernous hemangioma", "benign mucosal nevus",
}


def fototipo(v):
    nums = [int(x) for x in str(v).replace(" ", "").split(",") if x.isdigit()]
    m = max(nums) if nums else None
    return None if m is None else ("I-II" if m <= 2 else "III-IV" if m <= 4 else "V-VI")


# ----------------------------------------------------------------------------- extracción
def extract(a):
    import timm
    import torch
    from PIL import Image

    df = pd.read_excel(a.xlsx)
    df["photo_id"] = df["photo_id"].astype(str).str.strip()
    paths = {p.stem.strip(): p for p in Path(a.images).rglob("*")
             if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".jfif"}}
    # Variantes de nombre: con o sin "_cropped"
    for pid in df["photo_id"]:
        if pid not in paths:
            for alt in (pid + "_cropped", pid.replace("_cropped", "")):
                if alt in paths:
                    paths[pid] = paths[alt]
                    break
    falta = sorted(set(df["photo_id"]) - set(paths))
    if falta:
        print(f"No se encontraron {len(falta)} fotos: {falta}")
        if not a.omitir_faltantes:
            raise SystemExit("Revisa --images, o vuelve a correr con --omitir-faltantes para excluirlas.")
        df = df[~df["photo_id"].isin(falta)].reset_index(drop=True)
        print(f"Se excluyen; quedan {len(df)} fotos.")
    model = timm.create_model(a.model, pretrained=True, num_classes=0).eval()
    for p in model.parameters():
        p.requires_grad = False
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    feats = []
    with torch.no_grad():
        for i in range(0, len(df), a.batch):
            ids = df["photo_id"].iloc[i:i + a.batch]
            x = torch.stack([tf(Image.open(paths[n]).convert("RGB")) for n in ids]).to(dev)
            feats.append(model(x).float().cpu().numpy())
            print(f"  {min(i + a.batch, len(df))}/{len(df)}")
    X = np.concatenate(feats)
    np.savez_compressed(
        a.out, X=X, model=a.model, foto=df["photo_id"].to_numpy(), paciente=df["deidentified_patient_id"].to_numpy(),
        fototipo=df["fitzpatrick_skin_type"].map(fototipo).astype(str).to_numpy(),
        malignant=(df["benign/malignant"].str.lower().str.strip() == "malignant").astype(int).to_numpy(),
        dx=df["diagnosis_general"].astype(str).str.strip().to_numpy(),
        presentacion=df["dermatological_presentation"].astype(str).str.strip().to_numpy())
    print(f"Guardado {a.out}: {X.shape}")


# ----------------------------------------------------------------------------- utilidades
def auc_pacientes(y, p, pac, n=2000):
    if y.min() == y.max():
        return None, [None, None]
    rng = np.random.default_rng(SEED)
    u = np.unique(pac)
    idx = {k: np.where(pac == k)[0] for k in u}
    v = []
    for _ in range(n):
        i = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], p[i]))
    return round(roc_auc_score(y, p), 3), [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def subconjuntos(ye, dx, pres):
    d = np.char.lower(dx.astype(str))
    comp = np.array([(ye[i] == 1 and any(d[i].startswith(m) for m in MALIGNAS_COMP)) or
                     (ye[i] == 0 and d[i] in BENIGNAS_COMP) for i in range(len(ye))])
    return {"todas": np.ones(len(ye), bool), "comparables": comp, "tumoraciones": pres == "growth"}


# ----------------------------------------------------------------------------- evaluación
def evaluar(a):
    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    X, y, split, tono = m["X"][:, :D], m["dx"].astype(str), m["split"].astype(str), m["tone_group"].astype(str)
    tr, va = split == "train", split == "val"
    dev = tr | va
    C = min(a.Cs, key=lambda c: log_loss(y[va], modelo(c).fit(X[tr], y[tr]).predict_proba(X[va]), labels=sorted(set(y[tr]))))
    Xm, ymm, tm = X[dev], np.isin(y[dev], MALIGNOS).astype(int), tono[dev]
    print(f"BSA-clínico ({D} dims), C = {C}")

    # umbrales por tono en MILK10k (fuera de pliegue)
    strat = pd.Series(y[dev]) + "|" + pd.Series(tm)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    oc, ok = np.zeros(dev.sum()), np.zeros(dev.sum())
    for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xm, strat):
        oc[f_te] = p_mal(modelo(C).fit(Xm[f_tr], y[dev][f_tr]), Xm[f_te])
        ok[f_te] = Indice(Xm[f_tr], ymm[f_tr], tm[f_tr]).p(Xm[f_te], tm[f_te])
    om = 1 / (1 + np.exp(-(logit(oc) + logit(ok)) / 2))
    U = {"global_95": {g: umbral(om, ymm, 0.95) for g in GRUPO.values()},
         "por_tono_95": {g: umbral(om[tm == g], ymm[tm == g], 0.95) for g in GRUPO.values()}}

    e = np.load(a.ddi2, allow_pickle=True)
    Xe, ye, ft, pac = e["X"], e["malignant"].astype(int), e["fototipo"].astype(str), e["paciente"]
    if Xe.shape[1] != D:
        raise SystemExit(f"Dimensiones distintas: DDI-2 {Xe.shape[1]} vs MILK {D}.")
    ok_ft = ft != "None"
    te = np.array([GRUPO.get(f, "medio_2") for f in ft])
    subs = subconjuntos(ye, e["dx"], e["presentacion"].astype(str))
    print("Fotos por fototipo:", pd.Series(ft).value_counts().to_dict(), "| malignas:", int(ye.sum()),
          "| comparables:", int(subs["comparables"].sum()), "| tumoraciones:", int(subs["tumoraciones"].sum()))

    clf = modelo(C).fit(Xm, y[dev])
    p_clf = p_mal(clf, Xe)
    p_evi = Indice(Xm, ymm, tm).p(Xe, te)
    p_com = 1 / (1 + np.exp(-(logit(p_clf) + logit(p_evi)) / 2))

    # ---------------- (a) validación directa
    filas = []
    for an, sel in subs.items():
        for f in ["todos", "I-II", "III-IV", "V-VI"]:
            mm = sel & ok_ft & (np.ones(len(ye), bool) if f == "todos" else ft == f)
            if mm.sum() == 0:
                continue
            yy = ye[mm]
            fila = {"analisis": an, "fototipo": f, "fotos": int(mm.sum()), "pacientes": int(len(np.unique(pac[mm]))),
                    "malignas": int(yy.sum())}
            for k, p in [("clasificador", p_clf), ("evidencia", p_evi), ("combinada", p_com)]:
                fila[f"AUROC_{k}"], fila[f"IC95_{k}"] = auc_pacientes(yy, p[mm], pac[mm])
            for nombre, u in U.items():
                flag = p_com[mm] >= np.array([u[g] for g in te[mm]])
                fila[f"sens_{nombre}"] = round(float(flag[yy == 1].mean()), 3) if yy.any() else None
                fila[f"espec_{nombre}"] = round(float(1 - flag[yy == 0].mean()), 3) if (yy == 0).any() else None
            filas.append(fila)
    directa = pd.DataFrame(filas)

    # ---------------- (b) memoria adaptable, CV agrupada por paciente
    extra = None
    if a.ddi:
        d1 = np.load(a.ddi, allow_pickle=True)
        extra = (d1["X"], d1["malignant"].astype(int), np.array([FST_DDI[f][1] for f in d1["fst"].astype(int)]))
    configs = ["milk", "milk+ddi2", "solo_ddi2"] + (["milk+ddi"] if extra else [])
    estr = pd.Series(ft).astype(str) + "|" + pd.Series(ye).astype(str)
    res = []
    for rep in range(a.repeticiones):
        P = {c: np.zeros(len(ye)) for c in configs}
        for f_tr, f_te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(Xe, estr, groups=pac):
            mem = {"milk": (Xm, ymm, tm),
                   "milk+ddi2": (np.vstack([Xm, Xe[f_tr]]), np.r_[ymm, ye[f_tr]], np.r_[tm, te[f_tr]]),
                   "solo_ddi2": (Xe[f_tr], ye[f_tr], te[f_tr])}
            if extra:
                mem["milk+ddi"] = (np.vstack([Xm, extra[0]]), np.r_[ymm, extra[1]], np.r_[tm, extra[2]])
            for c, (Xi, yi, ti) in mem.items():
                P[c][f_te] = Indice(Xi, yi, ti).p(Xe[f_te], te[f_te])
        for c in configs:
            pm = 1 / (1 + np.exp(-(logit(p_clf) + logit(P[c])) / 2))
            for an, sel in subs.items():
                for f in ["todos", "III-IV"]:
                    mm = sel & ok_ft & (np.ones(len(ye), bool) if f == "todos" else ft == f)
                    yy = ye[mm]
                    if yy.min() == yy.max():
                        continue
                    res.append({"repeticion": rep, "memoria": c, "analisis": an, "fototipo": f, "fotos": int(mm.sum()),
                                "malignas": int(yy.sum()), "AUROC_evidencia": roc_auc_score(yy, P[c][mm]),
                                "AUROC_combinada": roc_auc_score(yy, pm[mm])})
    r = pd.DataFrame(res)
    memoria = r.groupby(["memoria", "analisis", "fototipo", "fotos", "malignas"], sort=False)[
        ["AUROC_evidencia", "AUROC_combinada"]].agg(["mean", "std"])
    memoria.columns = [f"{x}_{s}" for x, s in memoria.columns]
    memoria = memoria.reset_index().round(3)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    directa.to_csv(out / "ddi2_directa.csv", index=False)
    memoria.to_csv(out / "ddi2_memoria.csv", index=False)
    pd.DataFrame({"foto": e["foto"], "paciente": pac, "fototipo": ft, "malignant": ye, "dx": e["dx"],
                  "presentacion": e["presentacion"], "comparable": subs["comparables"],
                  "p_clasificador": p_clf.round(4), "p_evidencia": p_evi.round(4), "p_combinada": p_com.round(4)}
                 ).to_csv(out / "ddi2_predicciones.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n(a) Validación directa. AUROC con IC95 por bootstrap de pacientes:")
    print(directa[["analisis", "fototipo", "fotos", "pacientes", "malignas", "AUROC_clasificador", "AUROC_evidencia",
                   "AUROC_combinada", "IC95_combinada"]].to_string(index=False))
    print("\nSensibilidad / especificidad de la combinada con umbrales de MILK10k:")
    print(directa[["analisis", "fototipo", "sens_global_95", "espec_global_95", "sens_por_tono_95", "espec_por_tono_95"]].to_string(index=False))
    print(f"\n(b) Memoria adaptable (CV agrupada por paciente, {a.repeticiones} repeticiones):")
    print(memoria[["memoria", "analisis", "fototipo", "fotos", "malignas", "AUROC_evidencia_mean", "AUROC_combinada_mean"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("extract")
    x.add_argument("--xlsx", required=True)
    x.add_argument("--images", required=True)
    x.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
    x.add_argument("--batch", type=int, default=32)
    x.add_argument("--out", default="feats_ddi2_dinov2.npz")
    x.add_argument("--omitir-faltantes", action="store_true", help="excluye las fotos que no se encuentren (y las lista)")
    v = sub.add_parser("evaluar")
    v.add_argument("--milk", required=True)
    v.add_argument("--ddi2", required=True)
    v.add_argument("--ddi", default=None, help="opcional: feats de DDI para la memoria MILK10k + DDI")
    v.add_argument("--Cs", type=float, nargs="+", default=[0.001, 0.003, 0.01, 0.03])
    v.add_argument("--repeticiones", type=int, default=5)
    v.add_argument("--out", default="validacion_ddi2")
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else evaluar(a)


if __name__ == "__main__":
    main()
