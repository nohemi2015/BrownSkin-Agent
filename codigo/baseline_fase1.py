"""BrownSkin-Agent (BSA) - Fase 1, línea base (a):
modelo fundacional CONGELADO + clasificador lineal, sobre MILK10k partido por lesión.

Pasos:
  1) extract : extrae embeddings de la imagen clínica y la dermatoscópica de cada lesión
               (se concatenan -> un vector por lesión) y los guarda en un .npz.
  2) train   : entrena regresión logística (pesos balanceados), elige C en validación
               y reporta métricas globales y por grupo de tono de piel.

Ejemplo:
  python baseline_fase1.py extract --split-csv splits/milk10k_split_por_lesion.csv \
      --images MILK10k_Training_Input --model vit_base_patch14_dinov2.lvd142m --out feats_dinov2.npz
  python baseline_fase1.py train --feats feats_dinov2.npz --out resultados_dinov2

Notas:
- skin_tone_class en MILK10k: 0 = muy oscuro ... 5 = muy claro.
- La prueba INTERNA (split == 'test') solo se evalúa con --eval-test, una vez elegido todo en validación.
- El conjunto oficial MILK10k_Test_Input no se usa aquí: se reserva para el leaderboard.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

MALIGNOS = ["MEL", "BCC", "SCCKA", "MAL_OTH"]
TONOS = ["oscuro_0-1", "medio_2", "claro_3-5"]
SEED = 42
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


# ----------------------------------------------------------------------------- extracción
def extract(a):
    import timm
    import torch
    from PIL import Image

    torch.manual_seed(SEED)
    df = pd.read_csv(a.split_csv)
    df["modality"] = np.where(df["image_type"].str.startswith("dermoscopic"), "derm", "clin")

    # Índice isic_id -> ruta, buscando en cualquier subcarpeta
    paths = {p.stem: p for p in Path(a.images).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    falta = sorted(set(df["isic_id"]) - set(paths))
    if falta:
        raise SystemExit(f"Faltan {len(falta)} imágenes (ej. {falta[:3]}). Revisa --images.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.model.startswith("hf:"):
        # Modelos CLIP de Hugging Face, p. ej. MONET: --model hf:suinleelab/monet
        from transformers import CLIPImageProcessor, CLIPModel
        repo = a.model[3:]
        model = CLIPModel.from_pretrained(repo)
        proc = CLIPImageProcessor.from_pretrained(repo)
        tf = lambda im: proc(images=im, return_tensors="pt")["pixel_values"][0]
        forward = lambda x: model.get_image_features(pixel_values=x)
    else:
        model = timm.create_model(a.model, pretrained=not a.no_pretrained, num_classes=0)
        cfg = timm.data.resolve_data_config({}, model=model)
        tf = timm.data.create_transform(**cfg)
        forward = model
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    # Auditoría: confirmar que el modelo está congelado y cargado (lección del ViT congelado en silencio)
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Modelo {a.model}: {n_total/1e6:.1f} M parámetros, entrenables: {n_train}")
    model.to(device)

    ids = df["isic_id"].tolist()
    feats = {}
    with torch.no_grad():
        for i in range(0, len(ids), a.batch):
            batch_ids = ids[i:i + a.batch]
            x = torch.stack([tf(Image.open(paths[k]).convert("RGB")) for k in batch_ids]).to(device)
            f = forward(x)
            f = (f if torch.is_tensor(f) else f.pooler_output).float().cpu().numpy()
            feats.update(dict(zip(batch_ids, f)))
            if (i // a.batch) % 20 == 0:
                print(f"  {i + len(batch_ids)}/{len(ids)} imágenes")

    les = df.drop_duplicates("lesion_id")[["lesion_id", "dx", "skin_tone_class", "tone_group", "split"]].reset_index(drop=True)
    piv = df.pivot(index="lesion_id", columns="modality", values="isic_id").loc[les["lesion_id"]]
    X = np.stack([np.concatenate([feats[c], feats[d]]) for c, d in zip(piv["clin"], piv["derm"])])

    # Auditoría: embeddings no constantes
    if np.allclose(X.std(axis=0).mean(), 0):
        raise SystemExit("Los embeddings son constantes: algo falló en la carga del modelo.")
    np.savez_compressed(a.out, X=X, model=a.model, **{c: les[c].to_numpy() for c in les.columns})
    print(f"Guardado {a.out}: {X.shape[0]} lesiones x {X.shape[1]} dimensiones")


# ----------------------------------------------------------------------------- métricas
def ece(y_true_idx, proba, n_bins=15):
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    acc = (pred == y_true_idx).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def metricas(y, proba, classes, umbral_malig):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    idx = {c: i for i, c in enumerate(classes)}
    yi = np.array([idx[v] for v in y])
    pred = proba.argmax(axis=1)
    malig_col = [idx[c] for c in MALIGNOS if c in idx]
    p_malig = proba[:, malig_col].sum(axis=1)
    y_malig = np.isin(y, MALIGNOS).astype(int)
    out = {
        "n_lesiones": int(len(y)),
        "exactitud_balanceada": float(balanced_accuracy_score(yi, pred)),
        "ECE": float(ece(yi, proba)),
        "n_malignas": int(y_malig.sum()),
    }
    if 0 < y_malig.sum() < len(y_malig):
        out["AUROC_maligno_vs_benigno"] = float(roc_auc_score(y_malig, p_malig))
    flag = p_malig >= umbral_malig
    if y_malig.sum():
        out["sensibilidad_malignas"] = float(flag[y_malig == 1].mean())
    if (y_malig == 0).sum():
        out["especificidad_malignas"] = float(1 - flag[y_malig == 0].mean())
    mel = y == "MEL"
    if mel.sum():
        out["n_MEL"] = int(mel.sum())
        out["sensibilidad_MEL"] = float(flag[mel].mean())
    return out


def bootstrap_ic(y, proba, classes, umbral, clave, n=1000):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        m = metricas(y[i], proba[i], classes, umbral)
        if clave in m:
            vals.append(m[clave])
    if len(vals) < 50:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ----------------------------------------------------------------------------- entrenamiento
def train(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = np.load(a.feats, allow_pickle=True)
    X, y, split, tono = d["X"], d["dx"].astype(str), d["split"].astype(str), d["tone_group"].astype(str)
    tr, va, te = split == "train", split == "val", split == "test"
    print(f"Modelo de embeddings: {d['model']} | train {tr.sum()} · val {va.sum()} · test {te.sum()}")

    from sklearn.metrics import log_loss

    mejor = None
    for C in a.Cs:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
        clf.fit(X[tr], y[tr])
        classes = list(clf.classes_)
        pv = clf.predict_proba(X[va])
        m = metricas(y[va], pv, classes, 0.5)
        ll = log_loss(y[va], pv, labels=classes)
        print(f"  C={C:<8} val: exactitud balanceada = {m['exactitud_balanceada']:.3f} · log-loss = {ll:.3f}")
        score = ll if a.criterio == "logloss" else -m["exactitud_balanceada"]
        if mejor is None or score < mejor[1]:
            mejor = (C, score, clf)
    C, _, clf = mejor
    if C in (min(a.Cs), max(a.Cs)):
        print("  AVISO: la mejor C está en el borde de la búsqueda; amplía --Cs.")
    classes = list(clf.classes_)
    print(f"Mejor C = {C}")

    # Umbral de malignidad fijado en validación para sensibilidad >= objetivo (no se toca en test)
    pv = clf.predict_proba(X[va])
    malig_col = [classes.index(c) for c in MALIGNOS if c in classes]
    pm = pv[:, malig_col].sum(axis=1)
    ym = np.isin(y[va], MALIGNOS)
    umbral = float(np.quantile(pm[ym], 1 - a.sens_objetivo))
    print(f"Umbral de malignidad (sensibilidad objetivo {a.sens_objetivo:.0%} en val): {umbral:.3f}")

    evals = {"val": va}
    if a.eval_test:
        evals["test_interno"] = te
    res = {"modelo": str(d["model"]), "C": C, "umbral_malignidad": umbral, "resultados": {}}
    filas = []
    for nombre, mask in evals.items():
        p = clf.predict_proba(X[mask])
        res["resultados"][nombre] = {"global": metricas(y[mask], p, classes, umbral)}
        res["resultados"][nombre]["global"]["IC95_exactitud_balanceada"] = bootstrap_ic(y[mask], p, classes, umbral, "exactitud_balanceada")
        for g in TONOS:
            gm = tono[mask] == g
            if gm.sum() == 0:
                continue
            mg = metricas(y[mask][gm], p[gm], classes, umbral)
            mg["IC95_sensibilidad_malignas"] = bootstrap_ic(y[mask][gm], p[gm], classes, umbral, "sensibilidad_malignas")
            res["resultados"][nombre][g] = mg
        for g, m in res["resultados"][nombre].items():
            filas.append({"conjunto": nombre, "grupo": g, **{k: v for k, v in m.items() if not k.startswith("IC95")}})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metricas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(out / "metricas_por_tono.csv", index=False)
    pd.set_option("display.width", 200)
    print(tabla.round(3).to_string(index=False))
    print(f"\nResultados en {out}/ . Ojo: con < 20 lesiones de tono oscuro, los IC95 son muy amplios.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--split-csv", required=True)
    e.add_argument("--images", required=True, help="carpeta MILK10k_Training_Input")
    e.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m", help="modelo de timm (p. ej. efficientnet_b1) o CLIP de Hugging Face con prefijo hf: (p. ej. hf:suinleelab/monet)")
    e.add_argument("--batch", type=int, default=32)
    e.add_argument("--no-pretrained", action="store_true", help="solo para pruebas")
    e.add_argument("--out", default="feats.npz")
    t = sub.add_parser("train")
    t.add_argument("--feats", required=True)
    t.add_argument("--Cs", type=float, nargs="+", default=[0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1.0])
    t.add_argument("--criterio", choices=["logloss", "exactitud"], default="logloss",
                   help="cómo elegir C en validación (logloss es más estable con clases pequeñas)")
    t.add_argument("--sens-objetivo", type=float, default=0.95)
    t.add_argument("--eval-test", action="store_true", help="evalúa la prueba interna; úsalo una sola vez al final")
    t.add_argument("--out", default="resultados")
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else train(a)


if __name__ == "__main__":
    main()
