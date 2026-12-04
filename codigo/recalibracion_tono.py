"""BrownSkin-Agent (BSA) - Fase 1, primera pieza del verificador:
umbral de malignidad recalibrado por grupo de tono de piel.

Idea: el AUROC es parecido en todos los tonos, pero un umbral único deja pasar más cánceres
en piel media y oscura. Aquí se fija un umbral POR GRUPO para alcanzar la misma sensibilidad
objetivo en cada uno (post-procesamiento tipo "igualdad de oportunidades", Hardt et al. 2016).

Diseño sin fuga:
  - Los umbrales se fijan con predicciones FUERA DE PLIEGUE (CV de 5 pliegues) sobre TRAIN,
    porque validación solo tiene 5 malignas de tono oscuro.
  - El modelo final se entrena con todo TRAIN y se evalúa en VALIDACIÓN, que no se usa para nada más.

Estrategias comparadas:
  global        un umbral para todos (sensibilidad objetivo en todo train)
  por_tono      un umbral por grupo, misma sensibilidad objetivo en cada grupo
  por_tono_prud igual, pero con sensibilidad objetivo más alta en tonos medio y oscuro (modo prudente)

Uso:
  python recalibracion_tono.py --feats feats_dinov2.npz --C 0.01 --out recalibracion_dinov2

Nota: en uso real el tono de piel no viene anotado; lo estimaría el agente de Calidad y dominio.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
MALIGNOS = ["MEL", "BCC", "SCCKA", "MAL_OTH"]
TONOS = ["oscuro_0-1", "medio_2", "claro_3-5"]
SEED = 42


def p_maligno(clf, X):
    cl = list(clf.classes_)
    return clf.predict_proba(X)[:, [cl.index(c) for c in MALIGNOS if c in cl]].sum(axis=1)


def modelo(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def umbral(p, ymal, sens):
    """Mayor umbral que logra al menos `sens` de sensibilidad."""
    pos = np.sort(p[ymal == 1])
    k = int(np.floor((1 - sens) * len(pos)))
    return float(pos[k]) if len(pos) else 0.5


def sens_spec(p, ymal, t):
    f = p >= t
    s = f[ymal == 1].mean() if (ymal == 1).any() else np.nan
    e = 1 - f[ymal == 0].mean() if (ymal == 0).any() else np.nan
    return s, e, f.mean()


def ic(p, ymal, t, n=2000):
    rng = np.random.default_rng(SEED)
    ss, ee = [], []
    for _ in range(n):
        i = rng.integers(0, len(p), len(p))
        s, e, _ = sens_spec(p[i], ymal[i], t)
        ss.append(s)
        ee.append(e)
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return q(ss), q(ee)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--C", type=float, required=True, help="la C elegida por baseline_fase1.py")
    ap.add_argument("--sens", type=float, default=0.95, help="sensibilidad objetivo")
    ap.add_argument("--sens-prudente", type=float, default=0.98, help="objetivo en tonos medio y oscuro (modo prudente)")
    ap.add_argument("--out", default="recalibracion")
    a = ap.parse_args()

    d = np.load(a.feats, allow_pickle=True)
    X, y, split, tono, lid = d["X"], d["dx"].astype(str), d["split"].astype(str), d["tone_group"].astype(str), d["lesion_id"]
    ymal = np.isin(y, MALIGNOS).astype(int)
    tr, va = split == "train", split == "val"

    # 1) Predicciones fuera de pliegue en TRAIN (estratificadas por diagnóstico y tono)
    strat = pd.Series(y[tr]) + "|" + pd.Series(tono[tr])
    vc = strat.map(strat.value_counts())
    strat[vc < 5] = pd.Series(y[tr])[vc < 5]
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    oof = np.zeros(tr.sum())
    for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X[tr], strat):
        oof[f_te] = p_maligno(modelo(a.C).fit(X[tr][f_tr], y[tr][f_tr]), X[tr][f_te])

    # 2) Umbrales
    ytr, ttr = ymal[tr], tono[tr]
    t_global = umbral(oof, ytr, a.sens)
    umbrales = {
        "global": {g: t_global for g in TONOS},
        "por_tono": {g: umbral(oof[ttr == g], ytr[ttr == g], a.sens) for g in TONOS},
        "por_tono_prud": {g: umbral(oof[ttr == g], ytr[ttr == g], a.sens if g == "claro_3-5" else a.sens_prudente) for g in TONOS},
    }
    print("Malignas fuera de pliegue usadas para fijar umbrales:",
          {g: int(ytr[ttr == g].sum()) for g in TONOS})
    for k, u in umbrales.items():
        print(f"  {k:<14}", {g: round(v, 3) for g, v in u.items()})

    # 3) Modelo final con todo TRAIN, evaluación en VALIDACIÓN
    pv = p_maligno(modelo(a.C).fit(X[tr], y[tr]), X[va])
    yv, tv, lv = ymal[va], tono[va], lid[va]
    filas, fallidas = [], {}
    for k, u in umbrales.items():
        t_vec = np.array([u[g] for g in tv])
        f = pv >= t_vec
        fallidas[k] = sorted(lv[(yv == 1) & ~f].tolist())
        for g in ["global"] + TONOS:
            m = np.ones(len(yv), bool) if g == "global" else tv == g
            s = f[m][yv[m] == 1].mean()
            e = 1 - f[m][yv[m] == 0].mean()
            # IC por bootstrap con el vector de umbrales del grupo
            rng = np.random.default_rng(SEED)
            idx = np.where(m)[0]
            bs, be = [], []
            for _ in range(2000):
                i = rng.choice(idx, len(idx))
                fi, yi = f[i], yv[i]
                if (yi == 1).any():
                    bs.append(fi[yi == 1].mean())
                if (yi == 0).any():
                    be.append(1 - fi[yi == 0].mean())
            filas.append({
                "estrategia": k, "grupo": g, "n_lesiones": int(m.sum()), "n_malignas": int(yv[m].sum()),
                "umbral": round(u[g], 4) if g != "global" else None,
                "sensibilidad": round(float(s), 3),
                "IC95_sens": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                "especificidad": round(float(e), 3),
                "IC95_espec": [round(float(np.percentile(be, 2.5)), 3), round(float(np.percentile(be, 97.5)), 3)],
                "malignas_falladas": int(((yv[m] == 1) & ~f[m]).sum()),
                "tasa_referencia": round(float(f[m].mean()), 3),
            })

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(out / "recalibracion_por_tono.csv", index=False)
    (out / "recalibracion.json").write_text(json.dumps(
        {"feats": str(d["model"]), "C": a.C, "sens": a.sens, "sens_prudente": a.sens_prudente,
         "umbrales": umbrales, "malignas_falladas_val": fallidas}, indent=2, ensure_ascii=False))
    pd.set_option("display.width", 220)
    print(tabla.to_string(index=False))
    print("\nMalignas no detectadas en validación:", json.dumps(fallidas, indent=1))


if __name__ == "__main__":
    main()
