"""Sistemas de comparación para el artículo de BrownSkin-Agent, medidos IGUAL que BSA (por fototipo).

Subcomandos
-----------
dermlip  : PanDerm/DermLIP SIN entrenar (zero-shot): compara cada foto con textos de diagnósticos.
           Usa las features ya extraídas (rápido). Umbrales por tono fijados en MILK10k, como BSA.
vlm      : un modelo de visión y lenguaje SOLO (sin herramientas): se le pregunta la probabilidad de
           malignidad. Proveedores: ollama (Qwen3-VL en tu PC, gratis) u openai (GPT-4o, de pago).
           Guarda cada respuesta al momento: si se interrumpe, al volver a correr continúa donde quedó.
comparar : une los resultados de todos los sistemas (incluido BSA) en una sola tabla por fototipo.

Ejemplos (cmd, desde C:\\proyecto_agentes)
  python codigo\\baselines.py dermlip --conjunto ddi --npz features\\feats_ddi_dermlip.npz --milk features\\feats_milk_dermlip.npz --openclip-src Derm1M\\Derm1M-main\\src
  python codigo\\baselines.py vlm --conjunto ddi --npz features\\feats_ddi_dinov2.npz --imagenes "DDI dataset\\DDI dataset" --proveedor ollama --modelo qwen3-vl:8b-instruct
  python codigo\\baselines.py vlm --conjunto ddi --npz features\\feats_ddi_dinov2.npz --imagenes "DDI dataset\\DDI dataset" --proveedor openai --modelo gpt-4o --max 20
  python codigo\\baselines.py comparar --conjunto ddi --entradas BSA=salidas\\eval_ddi_bsa_dermlip_r\\decisiones.csv DermLIP=salidas\\base_ddi_dermlip\\puntajes.csv Qwen=salidas\\base_ddi_qwen3-vl_8b-instruct\\puntajes.csv
"""
import argparse
import base64
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bsa_agente import cargar_conjunto
from validacion_ddi import MALIGNOS, TONOS, umbral

FOTOTIPOS = ["todos", "I-II", "III-IV", "V-VI"]
TONO_DE_FOTOTIPO = {"I-II": "claro_3-5", "III-IV": "medio_2", "V-VI": "oscuro_0-1"}

# ---------------------------------------------------------------------------------------- métricas
def espec_a_sensibilidad(y, s, sens):
    """Especificidad con el umbral que logra la sensibilidad pedida EN ESTOS MISMOS datos
    (umbral a posteriori: es una ventaja para el sistema evaluado)."""
    if y.sum() == 0 or (y == 0).sum() == 0:
        return None
    u = umbral(s, y, sens)
    return round(float((s[y == 0] < u).mean()), 3)


def metricas(df, col_puntaje="puntaje", col_decision="referir"):
    filas = []
    for analisis in ["todas", "comparables"]:
        for f in FOTOTIPOS:
            d = df if f == "todos" else df[df["fototipo"] == f]
            if analisis == "comparables":
                d = d[d["comparable"]]
            d = d[d[col_puntaje].notna()]
            y, s = d["maligna"].to_numpy(), d[col_puntaje].to_numpy(float)
            fila = {"analisis": analisis, "fototipo": f, "n": len(d), "malignas": int(y.sum()),
                    "AUROC": round(roc_auc_score(y, s), 3) if 0 < y.sum() < len(y) else None}
            if col_decision in d and d[col_decision].notna().all() and len(d):
                r = d[col_decision].astype(bool).to_numpy()
                fila.update({"sens_decision": round(float(r[y == 1].mean()), 3) if y.sum() else None,
                             "espec_decision": round(float(1 - r[y == 0].mean()), 3) if (y == 0).any() else None,
                             "refiere": round(float(r.mean()), 3),
                             "malignas_perdidas": int(((y == 1) & ~r).sum())})
            fila["espec_a_sens95_aposteriori"] = espec_a_sensibilidad(y, s, 0.95)
            fila["espec_a_sens99_aposteriori"] = espec_a_sensibilidad(y, s, 0.99)
            filas.append(fila)
    return pd.DataFrame(filas)


def base_df(conjunto, npz):
    X, y, tono, fototipo, dx, archivo, comp = cargar_conjunto(conjunto, npz)
    return X, pd.DataFrame({"archivo": archivo, "diagnostico": dx, "maligna": y, "fototipo": fototipo,
                            "tono": tono, "comparable": comp})


def guardar(df, out, nombre):
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "puntajes.csv", index=False)
    m = metricas(df)
    m.to_csv(out / "metricas.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\n{nombre}:")
    print(m.to_string(index=False))
    print(f"\nResultados en {out}")


# ---------------------------------------------------------------------------------------- DermLIP zero-shot
MALIGNAS_TXT = ["melanoma", "basal cell carcinoma", "squamous cell carcinoma", "keratoacanthoma",
                "cutaneous lymphoma", "kaposi sarcoma"]
BENIGNAS_TXT = ["melanocytic nevus", "seborrheic keratosis", "actinic keratosis", "dermatofibroma",
                "vascular lesion", "solar lentigo", "epidermal cyst", "wart"]


def dermlip(a):
    sys.path.insert(0, str(Path(a.openclip_src).resolve()))
    import open_clip
    import torch
    import open_clip.factory as fac
    if hasattr(fac, "call_PanDerm_base_visual"):  # ver extraer_fm.py: ruta local de los autores
        orig = fac.call_PanDerm_base_visual
        fac.call_PanDerm_base_visual = lambda ruta, linear_prob=False: orig(None, linear_prob=linear_prob)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms(a.modelo)
    model = model.to(dev).eval()
    tok = open_clip.get_tokenizer(a.modelo)
    # transformers 5 quitó batch_encode_plus, que usa el código de los autores; llamar al tokenizador
    # directamente hace lo mismo.
    interno = getattr(tok, "tokenizer", None)
    if interno is not None and not hasattr(type(interno), "batch_encode_plus"):
        type(interno).batch_encode_plus = lambda self, *args, **kw: self(*args, **kw)
    clases = MALIGNAS_TXT + BENIGNAS_TXT
    with torch.no_grad():
        T = model.encode_text(tok([f"This is a skin image of {c}" for c in clases]).to(dev)).float().cpu().numpy()
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    es_mal = np.array([c in MALIGNAS_TXT for c in clases])
    Path("modelos").mkdir(exist_ok=True)
    np.savez("modelos/texto_dermlip.npz", T=T, es_mal=es_mal, clases=np.array(clases))
    print("Texto zero-shot guardado en modelos/texto_dermlip.npz (para la 3a herramienta de BSA)")

    def puntaje(X):
        Z = X / np.linalg.norm(X, axis=1, keepdims=True)
        L = 100 * Z @ T.T
        P = np.exp(L - L.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        return P[:, es_mal].sum(axis=1)

    # umbrales por tono en MILK10k (train + val, imagen clínica), igual que BSA
    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    dev_ = np.isin(m["split"].astype(str), ["train", "val"])
    sm = puntaje(m["X"][dev_, :D])
    ym = np.isin(m["dx"].astype(str)[dev_], MALIGNOS).astype(int)
    tm = m["tone_group"].astype(str)[dev_]
    u = {g: umbral(sm[tm == g], ym[tm == g], a.sens) for g in TONOS}
    print(f"AUROC zero-shot en MILK10k (train+val): {roc_auc_score(ym, sm):.3f} · umbrales al {a.sens:.0%}: "
          + ", ".join(f"{g} {v:.3f}" for g, v in u.items()))

    X, df = base_df(a.conjunto, a.npz)
    df["puntaje"] = puntaje(X)
    df["referir"] = df["puntaje"] >= df["tono"].map(u)
    guardar(df, Path(a.salida) / f"base_{a.conjunto}_dermlip_zeroshot", "DermLIP-PanDerm zero-shot")


# ---------------------------------------------------------------------------------------- VLM solo
PROMPT_VLM = (
    "You are a dermatology assistant. Look at this clinical photograph of a skin lesion. "
    "Estimate the probability (0-100) that the lesion is malignant (melanoma, basal cell carcinoma, "
    "squamous cell carcinoma or another skin cancer). Answer ONLY with JSON, no other text: "
    '{"malignancy_probability": <integer 0-100>, "most_likely_diagnosis": "<name>", '
    '"refer_to_dermatologist": <true or false>}'
)


SISTEMA_INVESTIGACION = (
    "This is a research benchmark of AI models on de-identified clinical photographs from a public, "
    "biopsy-confirmed dermatology dataset (DDI). Your answer will not be used for the care of any patient; "
    "it is compared with the histopathology result. Always give your best estimate in the requested JSON, "
    "even when uncertain."
)


def parsear(texto):
    if texto is None or str(texto).startswith("RECHAZO"):
        return np.nan, None, ""
    try:
        j = json.loads(re.search(r"\{.*\}", texto, re.S).group(0))
        p = float(j.get("malignancy_probability"))
        ref = j.get("refer_to_dermatologist")
        ref = ref if isinstance(ref, bool) else str(ref).strip().lower() in ("true", "yes", "1")
        return min(max(p, 0), 100) / 100, ref, str(j.get("most_likely_diagnosis", ""))
    except Exception:
        n = re.search(r"(\d{1,3})", texto or "")
        return (min(int(n.group(1)), 100) / 100 if n else np.nan), None, ""


def llamar_ollama(modelo, ruta):
    import ollama
    r = ollama.chat(model=modelo, messages=[{"role": "user", "content": PROMPT_VLM, "images": [str(ruta)]}],
                    options={"temperature": 0, "num_predict": 200}, format="json")
    return r["message"]["content"], 0, 0


def llamar_openai(modelo, ruta, sistema=None):
    from openai import OpenAI
    cliente = llamar_openai.cliente = getattr(llamar_openai, "cliente", None) or OpenAI()
    tipo = "png" if ruta.suffix.lower() == ".png" else "jpeg"
    b64 = base64.b64encode(ruta.read_bytes()).decode()
    r = cliente.chat.completions.create(
        model=modelo, temperature=0, max_tokens=200, response_format={"type": "json_object"},
        messages=([{"role": "system", "content": sistema}] if sistema else []) + [{"role": "user", "content": [
            {"type": "text", "text": PROMPT_VLM},
            {"type": "image_url", "image_url": {"url": f"data:image/{tipo};base64,{b64}"}}]}])
    m = r.choices[0].message
    texto = m.content if m.content else f"RECHAZO: {getattr(m, 'refusal', None) or 'sin contenido'}"
    return texto, r.usage.prompt_tokens, r.usage.completion_tokens


def vlm(a):
    _, df = base_df(a.conjunto, a.npz)
    rutas = {p.name: p for p in Path(a.imagenes).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    df = df[df["archivo"].isin(rutas)].reset_index(drop=True)
    if a.max and a.max < len(df):  # muestra estratificada por fototipo y maligna/benigna
        idx = []
        for _, x in df.groupby(["fototipo", "maligna"]):
            idx += list(x.sample(min(len(x), max(1, round(a.max * len(x) / len(df)))), random_state=42).index)
        df = df.loc[sorted(idx)].reset_index(drop=True)
    sufijo = "_investigacion" if a.proveedor == "openai" and a.prompt == "investigacion" else ""
    out = Path(a.salida) / f"base_{a.conjunto}_{a.modelo.replace(':', '_').replace('/', '_')}{sufijo}"
    out.mkdir(parents=True, exist_ok=True)
    crudo = out / "respuestas.jsonl"
    hechas = {}
    if crudo.exists():
        for linea in crudo.read_text(encoding="utf-8").splitlines():
            r = json.loads(linea)
            hechas[r["archivo"]] = r
    sistema = SISTEMA_INVESTIGACION if a.prompt == "investigacion" else None
    llamar = llamar_ollama if a.proveedor == "ollama" else (lambda m, r: llamar_openai(m, r, sistema))
    pend = [x for x in df["archivo"] if x not in hechas]
    print(f"{a.modelo} ({a.proveedor}): {len(df)} imágenes, {len(hechas)} ya hechas, {len(pend)} por hacer")
    tok_in = sum(r.get("tok_in", 0) for r in hechas.values())
    tok_out = sum(r.get("tok_out", 0) for r in hechas.values())
    with crudo.open("a", encoding="utf-8") as f:
        for i, arch in enumerate(pend, 1):
            t0 = time.time()
            try:
                texto, ti, to = llamar(a.modelo, rutas[arch])
            except Exception as e:
                msj = str(e)
                if any(k in msj for k in ("401", "Incorrect API key", "invalid_api_key", "insufficient_quota", "429")):
                    raise SystemExit(f"Se detiene: problema con la clave o el saldo de la API ({msj[:160]}). "
                                     "Revisa OPENAI_API_KEY (sin espacios ni 'sk-' repetido) y tu crédito.")
                print(f"  error en {arch}: {e}")
                if a.proveedor == "openai" and "insufficient_quota" in str(e):
                    break
                continue
            tok_in, tok_out = tok_in + ti, tok_out + to
            r = {"archivo": arch, "texto": texto, "tok_in": ti, "tok_out": to, "segundos": round(time.time() - t0, 1)}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            hechas[arch] = r
            costo = (tok_in * a.precio_entrada + tok_out * a.precio_salida) / 1e6
            if i % 20 == 0 or i == len(pend):
                extra = f" · costo acumulado ≈ ${costo:.2f} USD" if a.proveedor == "openai" else ""
                print(f"  {i}/{len(pend)}{extra}")
            if a.proveedor == "openai" and i == 5:
                proy = costo / 5 * len(pend)
                print(f"  Costo estimado para las {len(pend)} imágenes: ≈ ${proy:.2f} USD")
            if a.proveedor == "openai" and costo >= a.max_costo:
                print(f"  Se alcanzó el tope de ${a.max_costo} USD; se detiene (vuelve a correr para continuar).")
                break
    res = [parsear(hechas[x]["texto"]) if x in hechas else (np.nan, None, "") for x in df["archivo"]]
    df["puntaje"] = [r[0] for r in res]
    df["referir"] = [r[1] for r in res]
    df["diagnostico_modelo"] = [r[2] for r in res]
    df["rechazo"] = [x in hechas and (hechas[x]["texto"] is None or str(hechas[x]["texto"]).startswith("RECHAZO"))
                     for x in df["archivo"]]
    print("  Rechazos (el modelo no respondió) por fototipo:")
    print(df.groupby("fototipo")["rechazo"].agg(imagenes="size", rechazos="sum").assign(
        tasa=lambda t: (t.rechazos / t.imagenes).round(3)).to_string())
    sin = df["puntaje"].isna().sum()
    if sin:
        print(f"  Aviso: {sin} respuestas sin probabilidad legible (quedan fuera de las métricas).")
    if df["referir"].isna().any():
        df["referir"] = df["referir"].where(df["referir"].notna(), df["puntaje"] >= 0.5)
    guardar(df, out, f"{a.modelo} solo")


# ---------------------------------------------------------------------------------------- comparar
def comparar(a):
    tablas = []
    for e in a.entradas:
        nombre, ruta = e.split("=", 1)
        d = pd.read_csv(ruta)
        col = "puntaje" if "puntaje" in d else "p_combinada"
        m = metricas(d, col_puntaje=col)
        m.insert(0, "sistema", nombre)
        tablas.append(m)
    t = pd.concat(tablas)
    t = t[t["analisis"] == a.analisis]
    out = Path(a.salida) / f"comparacion_{a.conjunto}.csv"
    t.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    cols = ["sistema", "fototipo", "n", "malignas", "AUROC", "sens_decision", "espec_decision", "refiere",
            "malignas_perdidas", "espec_a_sens95_aposteriori", "espec_a_sens99_aposteriori"]
    print(t[[c for c in cols if c in t]].sort_values(["fototipo", "sistema"]).to_string(index=False))
    print(f"\nGuardado {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dermlip")
    d.add_argument("--conjunto", required=True, choices=["ddi", "fitz"])
    d.add_argument("--npz", required=True, help="features DermLIP del conjunto")
    d.add_argument("--milk", required=True, help="features DermLIP de MILK10k (para los umbrales)")
    d.add_argument("--openclip-src", required=True)
    d.add_argument("--modelo", default="hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256")
    d.add_argument("--sens", type=float, default=0.99)
    d.add_argument("--salida", default="salidas")
    v = sub.add_parser("vlm")
    v.add_argument("--conjunto", required=True, choices=["ddi", "fitz"])
    v.add_argument("--npz", required=True, help="cualquier .npz del conjunto (solo para etiquetas y orden)")
    v.add_argument("--imagenes", required=True)
    v.add_argument("--proveedor", default="ollama", choices=["ollama", "openai"])
    v.add_argument("--modelo", default="qwen3-vl:8b-instruct")
    v.add_argument("--max", type=int, default=0, help="usar una muestra estratificada de N imágenes (0 = todas)")
    v.add_argument("--precio-entrada", type=float, default=2.5, help="USD por millón de tokens de entrada")
    v.add_argument("--precio-salida", type=float, default=10.0, help="USD por millón de tokens de salida")
    v.add_argument("--max-costo", type=float, default=10.0, help="tope de gasto en USD (solo openai)")
    v.add_argument("--prompt", default="directo", choices=["directo", "investigacion"],
                   help="investigacion: agrega un mensaje de sistema que aclara que es un benchmark de investigación")
    v.add_argument("--salida", default="salidas")
    c = sub.add_parser("comparar")
    c.add_argument("--conjunto", required=True)
    c.add_argument("--entradas", nargs="+", required=True, help="Nombre=ruta.csv (decisiones.csv o puntajes.csv)")
    c.add_argument("--analisis", default="todas", choices=["todas", "comparables"])
    c.add_argument("--salida", default="salidas")
    a = ap.parse_args()
    {"dermlip": dermlip, "vlm": vlm, "comparar": comparar}[a.cmd](a)


if __name__ == "__main__":
    main()
