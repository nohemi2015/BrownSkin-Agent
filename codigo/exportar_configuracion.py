"""Exporta la configuración exacta del sistema congelado y las predicciones fuera de pliegue de MILK10K
(respuesta al comentario mayor 6 de la segunda revisión).

Genera en salidas\\configuracion:
  - configuracion.json y configuracion.csv: modelo de visión, dimensiones, C, regla, meta de sensibilidad,
    umbrales numéricos por tono (BSA y zero-shot), k, m, tau, referencia fuera de dominio, semilla, pliegues,
    tamaño de la memoria por tono, versiones de las librerías y huellas SHA-256 de los archivos congelados;
  - predicciones_oof_milk10k.csv: por lesión de desarrollo, su pliegue, tono, diagnóstico, puntuaciones
    fuera de pliegue (clasificador, evidencia, combinada) y si quedaría referida con el umbral congelado.
    MILK10K es CC-BY-NC, así que este archivo puede publicarse en el repositorio con esa licencia.

Uso (cmd, desde C:\\proyecto_agentes):
  python codigo\\exportar_configuracion.py --paquete modelos\\bsa_dermlip_r.joblib --milk features\\feats_milk_dermlip.npz --zeroshot modelos\\texto_dermlip.npz --commit 7cc7d0e
"""
import argparse
import hashlib
import importlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from bsa_agente import MALIGNOS, SEED, TONOS, combinar, modelo, umbrales_y_especificidad
from validacion_ddi import Indice, p_mal

K, M, TAU = 15, 5, 0.05  # valores fijos de la recuperación (bsa_agente.evidencia y validacion_ddi.Indice)


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def version(mod):
    try:
        return getattr(importlib.import_module(mod), "__version__", "instalado")
    except Exception:
        return "no instalado"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paquete", required=True)
    ap.add_argument("--milk", required=True)
    ap.add_argument("--zeroshot", default=None)
    ap.add_argument("--commit", default="", help="hash del commit de GitHub de la versión archivada")
    ap.add_argument("--salida", default="salidas")
    a = ap.parse_args()
    out = Path(a.salida) / "configuracion"
    out.mkdir(parents=True, exist_ok=True)

    P = joblib.load(a.paquete)
    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    dev = np.isin(m["split"].astype(str), ["train", "val"])
    Xd, yd = m["X"][dev, :D], m["dx"].astype(str)[dev]
    td, ld = m["tone_group"].astype(str)[dev], m["lesion_id"].astype(str)[dev]
    md = np.isin(yd, MALIGNOS).astype(int)
    strat = pd.Series(yd) + "|" + pd.Series(td)
    strat[strat.map(strat.value_counts()) < 5] = "raro"

    # predicciones fuera de pliegue, exactamente como en `preparar`
    oc, oe, pl = np.zeros(len(yd)), np.zeros(len(yd)), np.zeros(len(yd), int)
    tam = []
    for k, (f_tr, f_te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, strat)):
        oc[f_te] = p_mal(modelo(P["C"]).fit(Xd[f_tr], yd[f_tr]), Xd[f_te])
        oe[f_te] = Indice(Xd[f_tr], md[f_tr], td[f_tr]).p(Xd[f_te], td[f_te])
        pl[f_te] = k + 1
        tam.append(f"{len(f_tr)}/{len(f_te)}")
    s = combinar(oc, oe, P["regla"])
    u, esp = umbrales_y_especificidad(s, md, td, P["sens"])
    iguales = all(abs(u[g] - P["umbrales"][g]) < 1e-9 for g in TONOS)
    print("Comprobación: umbrales rehechos = paquete congelado:", iguales)

    pred = pd.DataFrame({"lesion_id": ld, "pliegue_oof": pl, "tono": td, "dx": yd, "maligna": md,
                         "p_clasificador": oc.round(6), "p_evidencia": oe.round(6), "p_bsa": s.round(6)})
    pred["referida_umbral_congelado"] = pred["p_bsa"] >= pred["tono"].map(P["umbrales"])
    pred.to_csv(out / "predicciones_oof_milk10k.csv", index=False)

    cfg = {
        "modelo_vision": P.get("modelo_vision"), "dimensiones": int(P.get("dims", D)),
        "clasificador": "StandardScaler + LogisticRegression multinomial (class_weight=balanced, max_iter=5000), "
                        "estandarización ajustada dentro de cada pliegue",
        "C": P["C"], "regla_combinacion": P["regla"], "meta_sensibilidad": P["sens"],
        "regla_umbral": "umbral = puntuación maligna en la posición floor((1 - meta) * n_malignas) de las puntuaciones "
                        "fuera de pliegue ordenadas; se refiere si p >= umbral (los empates se refieren)",
        "umbrales_BSA": {g: round(float(v), 6) for g, v in P["umbrales"].items()},
        "especificidad_oof_por_tono": {g: round(float(v), 4) for g, v in esp.items()},
        "malignas_oof_por_tono": {g: int(((td == g) & (md == 1)).sum()) for g in TONOS},
        "umbrales_zero_shot": ({g: round(float(v), 6) for g, v in P["zeroshot"]["umbrales"].items()}
                               if P.get("zeroshot") else "no incluidos en el paquete"),
        "recuperacion": {"k": K, "m_mismo_tono": M, "tau": TAU, "similitud": "coseno",
                         "tono_desconocido": "sin restricción de tono; umbral global"},
        "referencia_fuera_de_dominio_p5": round(float(P["sim_ref_p5"]), 6),
        "memoria": {"lesiones": int(len(P["dx"])), "malignas": int(np.isin(P["dx"], MALIGNOS).sum()),
                    "por_tono": {g: int((P["tono"] == g).sum()) for g in TONOS},
                    "malignas_por_tono": {g: int(((P["tono"] == g) & np.isin(P["dx"], MALIGNOS)).sum()) for g in TONOS}},
        "semilla": SEED, "pliegues": "StratifiedKFold(5, shuffle=True) estratificado por diagnóstico y grupo de tono",
        "tamano_pliegues_ajuste/consulta": tam,
        "regla_acral": "se refiere siempre si el sitio anatómico es acral; si no hay sitio, la regla no se aplica",
        "modelo_lenguaje": "qwen3-vl:8b-instruct (Ollama), temperatura 0",
        "versiones": {"python": platform.python_version(),
                      **{mod: version(mod) for mod in ["numpy", "pandas", "sklearn", "scipy", "joblib", "torch",
                                                        "open_clip", "timm", "ollama", "openai"]}},
        "sha256": {Path(r).name: sha256(r) for r in [a.paquete, a.milk] + ([a.zeroshot] if a.zeroshot else [])},
        "commit_github": a.commit or "indicar con --commit",
        "umbrales_reproducidos": iguales,
    }
    (out / "configuracion.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    plano = []
    for k_, v in cfg.items():
        if isinstance(v, dict):
            plano += [{"parametro": f"{k_}.{kk}", "valor": json.dumps(vv, ensure_ascii=False) if isinstance(vv, dict) else vv}
                      for kk, vv in v.items()]
        else:
            plano.append({"parametro": k_, "valor": v})
    pd.DataFrame(plano).to_csv(out / "configuracion.csv", index=False)
    print(json.dumps(cfg, indent=2, ensure_ascii=False))
    print(f"\nGuardado en {out}")


if __name__ == "__main__":
    main()
