"""BrownSkin-Agent (BSA) - Validación externa en DDI (Diverse Dermatology Images, Stanford).

DDI: 656 fotos CLÍNICAS confirmadas por biopsia, con fototipo de Fitzpatrick agrupado
(12 = I-II, 34 = III-IV, 56 = V-VI). No tiene dermatoscopía, así que se usa una versión de
BSA SOLO CON LA IMAGEN CLÍNICA (las primeras dimensiones del .npz de MILK10k).

Pasos:
  1) extract : embeddings DINOv2 de las imágenes de DDI (mismo modelo que en MILK10k)
  2) evaluar : entrena BSA-clínico con MILK10k (train + val), aplica a DDI y reporta por fototipo:
               AUROC de clasificador, evidencia y combinación; sensibilidad/especificidad con
               umbral global y por tono (95 % y 99 %).

Equivalencia aproximada de tono (limitación a reportar):
  Fitzpatrick I-II -> claro_3-5 · III-IV -> medio_2 · V-VI -> oscuro_0-1

Dos análisis:
  todas        las 656 imágenes
  comparables  malignas = melanoma, basocelular, espinocelular; benignas = lesiones con
               equivalente en MILK10k (nevos, queratosis, dermatofibroma, vasculares, etc.).
               Excluye linfomas, sarcoma de Kaposi, metástasis y enfermedades inflamatorias o infecciosas.

Uso:
  python validacion_ddi.py extract --csv "DDI dataset\\ddi_metadata.csv" --images "DDI dataset" --out feats_ddi_dinov2.npz
  python validacion_ddi.py evaluar --milk feats_dinov2.npz --ddi feats_ddi_dinov2.npz --out validacion_ddi
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
MALIGNOS = ["MEL", "BCC", "SCCKA", "MAL_OTH"]
TONOS = ["oscuro_0-1", "medio_2", "claro_3-5"]
FST = {12: ("I-II", "claro_3-5"), 34: ("III-IV", "medio_2"), 56: ("V-VI", "oscuro_0-1")}
MALIGNAS_COMPARABLES = ("melanoma", "basal-cell-carcinoma", "squamous-cell-carcinoma", "nodular-melanoma")
BENIGNAS_COMPARABLES = {
    "melanocytic-nevi", "dysplastic-nevus", "blue-nevus", "seborrheic-keratosis", "seborrheic-keratosis-irritated",
    "benign-keratosis", "solar-lentigo", "lichenoid-keratosis", "actinic-keratosis", "dermatofibroma", "angioma",
    "arteriovenous-hemangioma", "pyogenic-granuloma", "pigmented-spindle-cell-nevus-of-reed", "inverted-follicular-keratosis",
    "clear-cell-acanthoma", "acral-melanotic-macule", "glomangioma",
}


# ----------------------------------------------------------------------------- extracción
def extract(a):
    import timm
    import torch
    from PIL import Image

    df = pd.read_csv(a.csv, index_col=0)
    paths = {p.name: p for p in Path(a.images).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    falta = sorted(set(df["DDI_file"]) - set(paths))
    if falta:
        raise SystemExit(f"Faltan {len(falta)} imágenes (ej. {falta[:3]}). Revisa --images.")
    model = timm.create_model(a.model, pretrained=True, num_classes=0).eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"Modelo {a.model}: entrenables = {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    feats = []
    with torch.no_grad():
        for i in range(0, len(df), a.batch):
            f = df["DDI_file"].iloc[i:i + a.batch]
            x = torch.stack([tf(Image.open(paths[n]).convert("RGB")) for n in f]).to(dev)
            feats.append(model(x).float().cpu().numpy())
            print(f"  {min(i + a.batch, len(df))}/{len(df)}")
    X = np.concatenate(feats)
    np.savez_compressed(a.out, X=X, model=a.model, archivo=df["DDI_file"].to_numpy(),
                        fst=df["skin_tone"].to_numpy(), malignant=df["malignant"].astype(int).to_numpy(),
                        disease=df["disease"].to_numpy())
    print(f"Guardado {a.out}: {X.shape}")


# ----------------------------------------------------------------------------- evaluación
def modelo(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def p_mal(clf, X):
    cl = list(clf.classes_)
    return clf.predict_proba(X)[:, [cl.index(c) for c in MALIGNOS if c in cl]].sum(axis=1)


def umbral(p, y, sens):
    pos = np.sort(p[y == 1])
    return float(pos[int(np.floor((1 - sens) * len(pos)))]) if len(pos) else 0.5


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Indice:
    def __init__(self, X, ymal, tono):
        self.Z = X / np.linalg.norm(X, axis=1, keepdims=True)
        self.y, self.t = ymal.astype(float), tono

    def p(self, Xq, tq, k=15, m=5, tau=0.05):
        out = []
        for x, t in zip(Xq, tq):
            s = self.Z @ (x / np.linalg.norm(x))
            o = np.argsort(-s)
            mismo = o[self.t[o] == t][:m] if t != "desconocido" else o[:0]  # tono desconocido: sin restricción
            resto = o[~np.isin(o, mismo)][: k - len(mismo)]
            idx = np.concatenate([mismo, resto])
            w = np.exp((s[idx] - s[idx].max()) / tau)
            out.append((w * self.y[idx]).sum() / w.sum())
        return np.array(out)


def auc_ic(y, p, n=2000):
    if y.min() == y.max():
        return None, [None, None]
    rng = np.random.default_rng(SEED)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], p[i]))
    return round(roc_auc_score(y, p), 3), [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def evaluar(a):
    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    X, y, split, tono = m["X"][:, :D], m["dx"].astype(str), m["split"].astype(str), m["tone_group"].astype(str)
    ymal = np.isin(y, MALIGNOS).astype(int)
    tr, va = split == "train", split == "val"
    dev = tr | va  # desarrollo = train + val; la prueba interna sigue intacta

    # C por log-loss (entrena en train, mide en val), luego reentrena en desarrollo
    mejor = min(a.Cs, key=lambda C: log_loss(y[va], modelo(C).fit(X[tr], y[tr]).predict_proba(X[va]),
                                             labels=sorted(set(y[tr]))))
    print(f"BSA-clínico (solo imagen clínica, {D} dims). C = {mejor}")

    # Umbrales con predicciones fuera de pliegue en desarrollo
    Xd, yd, td, md = X[dev], y[dev], tono[dev], ymal[dev]
    strat = pd.Series(yd) + "|" + pd.Series(td)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    oc, ok = np.zeros(dev.sum()), np.zeros(dev.sum())
    for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, strat):
        oc[f_te] = p_mal(modelo(mejor).fit(Xd[f_tr], yd[f_tr]), Xd[f_te])
        ok[f_te] = Indice(Xd[f_tr], md[f_tr], td[f_tr]).p(Xd[f_te], td[f_te])
    om = 1 / (1 + np.exp(-(logit(oc) + logit(ok)) / 2))
    U = {"global_95": {g: umbral(om, md, 0.95) for g in TONOS},
         "por_tono_95": {g: umbral(om[td == g], md[td == g], 0.95) for g in TONOS},
         "por_tono_99": {g: umbral(om[td == g], md[td == g], 0.99) for g in TONOS}}

    # Aplicar a DDI
    e = np.load(a.ddi, allow_pickle=True)
    Xe, ye, fst, dis = e["X"], e["malignant"].astype(int), e["fst"].astype(int), e["disease"].astype(str)
    if Xe.shape[1] != D:
        raise SystemExit(f"Dimensiones distintas: DDI {Xe.shape[1]} vs MILK {D}. Usa el mismo modelo.")
    te = np.array([FST[f][1] for f in fst])
    P = {"clasificador": p_mal(modelo(mejor).fit(Xd, yd), Xe),
         "evidencia": Indice(Xd, md, td).p(Xe, te)}
    P["combinada"] = 1 / (1 + np.exp(-(logit(P["clasificador"]) + logit(P["evidencia"])) / 2))

    comparable = np.array([(ye[i] == 1 and dis[i].startswith(MALIGNAS_COMPARABLES)) or
                           (ye[i] == 0 and dis[i] in BENIGNAS_COMPARABLES) for i in range(len(ye))])
    filas = []
    for analisis, sel in [("todas", np.ones(len(ye), bool)), ("comparables", comparable)]:
        for f in [None, 12, 34, 56]:
            mm = sel & (np.ones(len(ye), bool) if f is None else fst == f)
            fila = {"analisis": analisis, "fototipo": "todos" if f is None else FST[f][0],
                    "n": int(mm.sum()), "n_malignas": int(ye[mm].sum())}
            for k, p in P.items():
                auc, ic = auc_ic(ye[mm], p[mm])
                fila[f"AUROC_{k}"], fila[f"IC95_{k}"] = auc, ic
            for nombre, u in U.items():
                t = np.array([u[g] for g in te])[mm]
                flag = P["combinada"][mm] >= t
                yy = ye[mm]
                fila[f"sens_{nombre}"] = round(float(flag[yy == 1].mean()), 3) if (yy == 1).any() else None
                fila[f"espec_{nombre}"] = round(float(1 - flag[yy == 0].mean()), 3) if (yy == 0).any() else None
            filas.append(fila)
    t = pd.DataFrame(filas)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "ddi_por_fototipo.csv", index=False)
    pd.DataFrame({"archivo": e["archivo"], "fst": fst, "malignant": ye, "disease": dis, "comparable": comparable,
                  **{f"p_{k}": np.round(v, 4) for k, v in P.items()}}).to_csv(out / "ddi_predicciones.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nAUROC (IC95) por fototipo:")
    print(t[["analisis", "fototipo", "n", "n_malignas", "AUROC_clasificador", "AUROC_evidencia", "AUROC_combinada", "IC95_combinada"]].to_string(index=False))
    print("\nSensibilidad / especificidad de la combinada con umbrales fijados en MILK10k:")
    print(t[["analisis", "fototipo", "sens_global_95", "espec_global_95", "sens_por_tono_95", "espec_por_tono_95",
             "sens_por_tono_99", "espec_por_tono_99"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("extract")
    x.add_argument("--csv", required=True)
    x.add_argument("--images", required=True)
    x.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
    x.add_argument("--batch", type=int, default=32)
    x.add_argument("--out", default="feats_ddi_dinov2.npz")
    v = sub.add_parser("evaluar")
    v.add_argument("--milk", required=True)
    v.add_argument("--ddi", required=True)
    v.add_argument("--Cs", type=float, nargs="+", default=[0.001, 0.003, 0.01, 0.03])
    v.add_argument("--out", default="validacion_ddi")
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else evaluar(a)


if __name__ == "__main__":
    main()
