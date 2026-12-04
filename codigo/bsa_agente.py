"""BrownSkin-Agent (BSA) - Fase 2: orquestador.

Une las piezas de la fase 1 en un agente que, para una foto clínica:
  1. Percepción   : extrae el embedding DINOv2 de la imagen.
  2. Clasificador : probabilidad de malignidad (regresión logística, BSA-clínico).
  3. Evidencia    : recupera 15 casos confirmados de MILK10k, al menos 5 del mismo tono de piel.
  4. Verificador  : decide con el umbral de seguridad del tono (99 % de sensibilidad) y aplica
                    reglas con información nueva: sitio acral, imagen fuera de dominio,
                    desacuerdo clasificador / evidencia.
  5. Descripción  : el modelo de visión y lenguaje (Qwen3-VL en Ollama) describe la lesión.
  6. Reporte      : el modelo de lenguaje redacta el reporte citando los casos recuperados.

La DECISIÓN la toman las herramientas (pasos 2-4), nunca el modelo de lenguaje: el reporte
empieza con una línea fija con la decisión, y el modelo solo redacta la explicación.
Cada caso deja una traza completa en JSON (qué herramienta dijo qué).

Uso (cmd, desde C:\\proyecto_agentes, con Ollama abierto):
  python codigo\\bsa_agente.py preparar --milk features\\feats_dinov2.npz
  python codigo\\bsa_agente.py caso --imagen FOTO.jpg --tono oscuro_0-1 --sitio "planta del pie"
  python codigo\\bsa_agente.py caso --imagen FOTO.jpg --sin-llm      (solo herramientas, sin Ollama)
  python codigo\\bsa_agente.py evaluar --conjunto ddi --npz features\\feats_ddi_dinov2.npz
  python codigo\\bsa_agente.py evaluar --conjunto ddi --npz features\\feats_ddi_dinov2.npz --imagenes "DDI dataset\\DDI dataset" --llm 60

--tono: oscuro_0-1 | medio_2 | claro_3-5 | desconocido   (escala MILK10k; Fitzpatrick V-VI ~ oscuro_0-1)
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from validacion_ddi import MALIGNOS, SEED, TONOS, Indice, logit, modelo, p_mal, umbral

RUTA_MODELO = Path("modelos") / "bsa_clinico.joblib"  # se puede cambiar con --paquete

NOMBRES = {
    "MEL": "melanoma", "BCC": "carcinoma basocelular", "SCCKA": "carcinoma espinocelular / queratoacantoma",
    "MAL_OTH": "otra neoplasia maligna", "AKIEC": "queratosis actínica / Bowen", "BKL": "queratosis benigna",
    "NV": "nevo", "DF": "dermatofibroma", "VASC": "lesión vascular", "INF": "lesión inflamatoria",
    "BEN_OTH": "otra lesión benigna",
}
ACRAL = ("palma", "planta", "uña", "subungu", "acral", "dedo del pie", "talón", "talon",
         "palm", "sole", "nail", "heel")


# ============================================================================ combinación
REGLAS = {
    "logit_media": "promedio de logits (fase 1)",
    "logit_media_recorte": "promedio de logits, cada probabilidad recortada a [0.02, 0.98]",
    "media": "promedio simple de probabilidades",
    "maximo": "la mayor de las dos probabilidades",
}


def combinar(p_clf, p_evi, regla):
    """Une la probabilidad del clasificador y la de los casos parecidos.
    Con 'logit_media', un clasificador casi seguro (p.ej. 0.001) anula a la evidencia aunque esta
    diga 0.75; las otras reglas limitan ese efecto."""
    p_clf, p_evi = np.asarray(p_clf, float), np.asarray(p_evi, float)
    if regla == "logit_media":
        return 1 / (1 + np.exp(-(logit(p_clf) + logit(p_evi)) / 2))
    if regla == "logit_media_recorte":
        c, e = np.clip(p_clf, 0.02, 0.98), np.clip(p_evi, 0.02, 0.98)
        return 1 / (1 + np.exp(-(np.log(c / (1 - c)) + np.log(e / (1 - e))) / 2))
    if regla == "media":
        return (p_clf + p_evi) / 2
    if regla == "maximo":
        return np.maximum(p_clf, p_evi)
    raise ValueError(f"regla desconocida: {regla}")


def puntaje_zeroshot(X, T, es_mal):
    """Probabilidad de malignidad 'zero-shot' (DermLIP/PanDerm): similitud de la imagen con textos de
    diagnósticos; suma de las probabilidades de los diagnósticos malignos."""
    X = np.atleast_2d(X)
    Z = X / np.linalg.norm(X, axis=1, keepdims=True)
    L = 100 * Z @ T.T
    Pz = np.exp(L - L.max(axis=1, keepdims=True))
    Pz /= Pz.sum(axis=1, keepdims=True)
    return Pz[:, es_mal].sum(axis=1)


def umbrales_y_especificidad(om, md, td, sens):
    """Umbral por tono a la sensibilidad objetivo y especificidad que resulta (todo fuera de pliegue)."""
    u, esp = {}, {}
    for g in TONOS:
        s = td == g
        u[g] = umbral(om[s], md[s], sens)
        esp[g] = float((om[s & (md == 0)] < u[g]).mean())
    u["desconocido"] = umbral(om, md, sens)
    return u, esp


# ============================================================================ preparar
def preparar(a):
    """Entrena BSA-clínico con MILK10k (train + val), fija umbrales fuera de pliegue y guarda todo."""
    m = np.load(a.milk, allow_pickle=True)
    D = m["X"].shape[1] // 2
    X, y = m["X"][:, :D], m["dx"].astype(str)
    split, tono, lesion = m["split"].astype(str), m["tone_group"].astype(str), m["lesion_id"].astype(str)
    dev = np.isin(split, ["train", "val"])  # la prueba interna sigue intacta
    Xd, yd, td, ld = X[dev], y[dev], tono[dev], lesion[dev]
    md = np.isin(yd, MALIGNOS).astype(int)

    print(f"Entrenando BSA-clínico: {dev.sum()} lesiones, {D} dimensiones, C = {a.C}")
    strat = pd.Series(yd) + "|" + pd.Series(td)
    strat[strat.map(strat.value_counts()) < 5] = "raro"
    oc, ok = np.zeros(len(yd)), np.zeros(len(yd))
    for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, strat):
        oc[f_te] = p_mal(modelo(a.C).fit(Xd[f_tr], yd[f_tr]), Xd[f_te])
        ok[f_te] = Indice(Xd[f_tr], md[f_tr], td[f_tr]).p(Xd[f_te], td[f_te])
    # Elegir cómo combinar clasificador y evidencia USANDO SOLO MILK10k (predicciones fuera de pliegue):
    # gana la regla con mayor especificidad en el PEOR grupo de tono, a la misma sensibilidad por tono.
    print(f"\nReglas de combinación (MILK10k fuera de pliegue, umbral por tono al {a.sens:.0%} de sensibilidad):")
    print(f"  {'regla':<22} " + " ".join(f"{'espec ' + g:>16}" for g in TONOS) + f" {'peor':>7} {'media':>7}")
    tabla = {}
    for r in REGLAS:
        u, esp = umbrales_y_especificidad(combinar(oc, ok, r), md, td, a.sens)
        tabla[r] = (min(esp.values()), float(np.mean(list(esp.values()))), u, esp)
        print(f"  {r:<22} " + " ".join(f"{esp[g]:>16.3f}" for g in TONOS) + f" {tabla[r][0]:>7.3f} {tabla[r][1]:>7.3f}")
    regla = a.regla or max(tabla, key=lambda r: (tabla[r][0], tabla[r][1]))
    umbrales = tabla[regla][2]
    print(f"Regla elegida: {regla} ({REGLAS[regla]})" + (" [fijada a mano]" if a.regla else " [elegida con MILK10k]"))

    # Tercera herramienta (opcional): PanDerm/DermLIP zero-shot. Regla fijada DE ANTEMANO (por seguridad):
    # se refiere si la combinación clasificador+evidencia O el zero-shot superan su umbral del tono.
    zs = None
    if a.zeroshot:
        t = np.load(a.zeroshot, allow_pickle=True)
        if t["T"].shape[1] != D:
            raise SystemExit(f"El texto zero-shot tiene {t['T'].shape[1]} dims y las features {D}: usa features DermLIP.")
        sz = puntaje_zeroshot(Xd, t["T"], t["es_mal"])
        uz, ez = umbrales_y_especificidad(sz, md, td, a.sens)
        o3 = (combinar(oc, ok, regla) >= np.array([umbrales[g] for g in td])) | (sz >= np.array([uz[g] for g in td]))
        print("Zero-shot en MILK10k: umbrales " + ", ".join(f"{g} {v:.4f}" for g, v in uz.items()))
        print("Regla de 3 herramientas (combinada O zero-shot), MILK10k: " + ", ".join(
            f"{g}: sens {o3[(td == g) & (md == 1)].mean():.3f} espec {1 - o3[(td == g) & (md == 0)].mean():.3f}" for g in TONOS))
        zs = {"T": t["T"], "es_mal": t["es_mal"], "umbrales": uz}

    # Similitud con el caso más parecido (sin contarse a sí mismo): referencia para "fuera de dominio"
    Z = Xd / np.linalg.norm(Xd, axis=1, keepdims=True)
    S = Z @ Z.T
    np.fill_diagonal(S, -1)
    sim_ref = float(np.percentile(S.max(axis=1), 5))

    paquete = {"clf": modelo(a.C).fit(Xd, yd), "X": Xd, "dx": yd, "tono": td, "lesion": ld, "regla": regla, "zeroshot": zs,
               "comparacion_reglas": {r: {"espec_por_tono": v[3], "umbrales": v[2]} for r, v in tabla.items()},
               "umbrales": umbrales, "sens": a.sens, "sim_ref_p5": sim_ref,
               "modelo_vision": str(m["model"]), "dims": D, "C": a.C}
    ruta = Path(a.paquete)
    ruta.parent.mkdir(exist_ok=True)
    joblib.dump(paquete, ruta)
    print(f"Umbrales al {a.sens:.0%} de sensibilidad: " + ", ".join(f"{k} {v:.3f}" for k, v in umbrales.items()))
    print(f"Referencia fuera de dominio (percentil 5 de similitud): {sim_ref:.3f}")
    print(f"Guardado {ruta}")


# ============================================================================ herramientas
class Percepcion:
    """Embedding congelado de la imagen (el mismo modelo con el que se hicieron las features).
    Acepta modelos de timm (p. ej. DINOv2) y de open_clip ("openclip:hf-hub:...", p. ej. PanDerm/DermLIP)."""

    def __init__(self, nombre, openclip_src=None):
        import torch
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if nombre.startswith("openclip:"):
            import sys
            if openclip_src:
                sys.path.insert(0, str(Path(openclip_src).resolve()))
            import open_clip
            import open_clip.factory as fac
            if hasattr(fac, "call_PanDerm_base_visual"):  # ver extraer_fm.py
                orig = fac.call_PanDerm_base_visual
                fac.call_PanDerm_base_visual = lambda ruta, linear_prob=False: orig(None, linear_prob=linear_prob)
            self.m, _, self.tf = open_clip.create_model_and_transforms(nombre[len("openclip:"):])
            self.m = self.m.to(self.dev).eval()
            self.f = self.m.encode_image
        else:
            import timm
            self.m = timm.create_model(nombre, pretrained=True, num_classes=0).eval().to(self.dev)
            self.tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=self.m))
            self.f = self.m

    def __call__(self, ruta):
        from PIL import Image
        with self.torch.no_grad():
            x = self.tf(Image.open(ruta).convert("RGB")).unsqueeze(0).to(self.dev)
            return self.f(x).float().cpu().numpy()[0]


def evidencia(P, x, tono, k=15, m=5, tau=0.05):
    """Casos parecidos de la memoria, al menos m del mismo tono. Devuelve probabilidad y casos citables."""
    Z = P["X"] / np.linalg.norm(P["X"], axis=1, keepdims=True)
    s = Z @ (x / np.linalg.norm(x))
    o = np.argsort(-s)
    mismo = o[P["tono"][o] == tono][:m] if tono != "desconocido" else o[:0]
    resto = o[~np.isin(o, mismo)][: k - len(mismo)]
    idx = np.concatenate([mismo, resto])
    w = np.exp((s[idx] - s[idx].max()) / tau)
    mal = np.isin(P["dx"][idx], MALIGNOS)
    casos = [{"lesion_id": P["lesion"][i], "diagnostico": NOMBRES.get(P["dx"][i], P["dx"][i]),
              "maligna": bool(mal[j]), "tono": P["tono"][i], "similitud": round(float(s[i]), 3),
              "peso": round(float(w[j] / w.sum()), 3), "mismo_tono": bool(P["tono"][i] == tono)}
             for j, i in enumerate(idx)]
    casos.sort(key=lambda c: -c["peso"])
    return float((w * mal).sum() / w.sum()), casos, float(s[o[0]])


def verificador(P, p_comb, p_clf, p_evi, tono, sitio, sim_max, p_zs=None):
    u = P["umbrales"][tono]
    uz = P["zeroshot"]["umbrales"][tono] if P.get("zeroshot") and p_zs is not None else None
    alarma_zs = uz is not None and p_zs >= uz
    alertas = []
    acral = bool(sitio) and any(w in sitio.lower() for w in ACRAL)
    if acral:
        alertas.append("Sitio acral (palmas, plantas o uñas): el melanoma acral es más frecuente en piel "
                       "morena y casi no está representado en los datos de entrenamiento. Se refiere siempre.")
    if sim_max < P["sim_ref_p5"]:
        alertas.append(f"La imagen se parece poco a los casos de la memoria (similitud {sim_max:.2f} < "
                       f"{P['sim_ref_p5']:.2f}): el resultado es menos confiable.")
    if (p_clf >= u) != (p_evi >= u):
        alertas.append(f"El clasificador ({p_clf:.2f}) y los casos parecidos ({p_evi:.2f}) no coinciden.")
    if tono == "desconocido":
        alertas.append("No se indicó el tono de piel: se usó el umbral general, no el del tono.")
    referir = p_comb >= u or acral or alarma_zs
    motivos = ([f"probabilidad combinada ≥ umbral del tono"] if p_comb >= u else []) + \
              (["puntuación zero-shot ≥ su umbral del tono"] if alarma_zs else []) + (["regla acral"] if acral else [])
    return {"decision": "REFERIR A DERMATOLOGÍA" if referir else "SIN SEÑALES DE ALARMA EN ESTA EVALUACIÓN",
            "referir": bool(referir), "umbral_tono": round(u, 3), "sensibilidad_objetivo": P["sens"],
            "umbral_zeroshot": None if uz is None else round(float(uz), 4),
            "similitud_referencia": round(P["sim_ref_p5"], 3),
            "motivo": "; ".join(motivos) if motivos else "ninguna herramienta supera su umbral del tono",
            "alertas": alertas}


# ============================================================================ modelo de lenguaje
PROMPT_DESCRIPCION = (
    "Eres un asistente de dermatología. Describe la lesión cutánea de la imagen con términos morfológicos: "
    "tipo de lesión, color(es), bordes, simetría, superficie y estructuras visibles. No des un diagnóstico "
    "y no estimes tamaños ni medidas (la foto no tiene escala). Si ves marcas de bolígrafo, reglas, etiquetas "
    "o vendajes, menciónalos como artefactos de la foto, no como parte de la lesión. "
    "Responde en español, en 5 viñetas cortas."
)

PROMPT_REPORTE = """Eres el redactor de reportes de BrownSkin-Agent, un sistema de APOYO al diagnóstico de lesiones de piel.
Recibes en JSON los resultados de las herramientas. Escribe un reporte breve para un médico, SOLO en español
(no uses palabras en inglés), con exactamente estas tres secciones y estos títulos:
Descripción: resume la descripción visual en una o dos frases.
Evidencia: menciona los 3 casos parecidos de mayor peso por su lesion_id, diagnóstico y tono, y luego copia TAL CUAL la frase del campo frase_conteo (no la cambies ni hagas tus propias cuentas). No todos los casos recuperados son del mismo tono que el paciente: nunca digas que lo son.
Motivo: la decisión se toma SOLO así: se refiere si la probabilidad combinada es mayor o igual que el umbral del tono,
o si la puntuación zero-shot (si existe) es mayor o igual que su umbral, o si se activó la regla acral; el campo
verificador.motivo dice cuál fue. Explica la decisión con esa comparación y después menciona TODAS las alertas como
advertencias. NO agregues otras razones (por ejemplo, el número de casos malignos o el tono de piel no deciden por sí solos).
Reglas estrictas:
- NO cambies ni contradigas la decisión del JSON. NO propongas un diagnóstico distinto de lo que dicen las herramientas.
- Usa solo datos que estén en el JSON. No inventes casos, cifras ni antecedentes. Copia los lesion_id exactamente.
- Escribe las probabilidades con dos decimales, tal como vienen.
- Escribe el tono de piel con palabras (piel oscura, piel media, piel clara), no con etiquetas como claro_3-5.
- Máximo 180 palabras. No escribas encabezado ni la decisión: ya se agregan aparte.

JSON:
"""

AVISO = ("Este reporte lo genera un prototipo de investigación. No sustituye la valoración médica "
         "ni es un dispositivo médico aprobado.")


def llm(modelo_vlm, prompt, imagen=None, reintentos=1):
    """Llama al modelo en Ollama. Usar la variante *instruct* (p. ej. qwen3-vl:8b-instruct): la etiqueta
    qwen3-vl:8b es la variante que 'piensa', y con ella la respuesta puede salir vacía.
    Si la respuesta sale vacía, reintenta una vez."""
    import ollama
    msg = {"role": "user", "content": prompt}
    if imagen:
        msg["images"] = [imagen]
    opciones = {"temperature": 0, "num_ctx": 8192, "num_predict": 800}
    extra = {} if "instruct" in modelo_vlm else {"think": False}
    for _ in range(reintentos + 1):
        try:
            r = ollama.chat(model=modelo_vlm, messages=[msg], options=opciones, **extra)
        except Exception as e:  # modelo sin soporte de 'think' o librería vieja
            if extra and "think" in str(e).lower() or isinstance(e, TypeError):
                extra = {}
                r = ollama.chat(model=modelo_vlm, messages=[msg], options=opciones)
            else:
                raise
        texto = (r["message"]["content"] or "").strip()
        if texto:
            return texto
    return ""


# ============================================================================ núcleo
def analizar(P, x, tono, sitio=""):
    """Pasos 2-4 (herramientas). No usa el modelo de lenguaje."""
    p_clf = float(p_mal(P["clf"], x[None])[0])
    p_evi, casos, sim_max = evidencia(P, x, tono)
    p_comb = float(combinar(p_clf, p_evi, P.get("regla", "logit_media")))
    zs = P.get("zeroshot")
    p_zs = float(puntaje_zeroshot(x, zs["T"], zs["es_mal"])[0]) if zs else None
    ver = verificador(P, p_comb, p_clf, p_evi, tono, sitio, sim_max, p_zs)
    return {"clasificador": round(p_clf, 3), "evidencia": round(p_evi, 3), "combinada": round(p_comb, 3),
            "zeroshot": None if p_zs is None else round(p_zs, 4),
            "similitud_maxima": round(sim_max, 3), "casos": casos, "verificador": ver}


TONO_TEXTO = {"oscuro_0-1": "piel oscura", "medio_2": "piel media", "claro_3-5": "piel clara",
              "desconocido": "tono no indicado"}


def datos_para_llm(h, descripcion, tono, sitio):
    casos = [{**c, "tono": TONO_TEXTO.get(c["tono"], c["tono"])} for c in h["casos"]]
    return {"descripcion_visual": descripcion, "tono_de_piel": TONO_TEXTO.get(tono, tono), "sitio": sitio or "no indicado",
            **{k: v for k, v in h.items() if k != "casos"},
            "casos_parecidos": casos, "malignos_entre_15": int(sum(c["maligna"] for c in h["casos"])),
            "frase_conteo": frase_conteo(h, tono)}


def frase_conteo(h, tono):
    """Frase con las cuentas de la evidencia, calculada por el sistema (el modelo solo la copia)."""
    n, m = len(h["casos"]), sum(c["maligna"] for c in h["casos"])
    mt = [c for c in h["casos"] if c["mismo_tono"]]
    if tono == "desconocido" or not mt:
        return f"De los {n} casos recuperados, {m} son malignos."
    k = sum(c["maligna"] for c in mt)
    return (f"De los {n} casos recuperados, {m} son malignos; {len(mt)} de ellos son de "
            f"{TONO_TEXTO.get(tono, tono)}, como el paciente, y de esos {k} son malignos.")


def redactar(modelo_vlm, imagen, h, tono, sitio):
    descripcion = llm(modelo_vlm, PROMPT_DESCRIPCION, imagen)
    reporte = llm(modelo_vlm, PROMPT_REPORTE + json.dumps(datos_para_llm(h, descripcion, tono, sitio),
                                                           ensure_ascii=False, indent=1))
    return descripcion, reporte


# ---- fidelidad del reporte: comprobaciones automáticas
NEGACIONES_REFERIR = ("no referir", "no requiere", "no es necesario", "no se recomienda referir", "sin necesidad",
                      "descarta", "tranquil", "no amerita", "no necesita")
AFIRMACIONES_REFERIR = ("se recomienda referir", "debe referirse", "referir a dermatolog", "se refiere")
CLAVES_ALERTA = {"Sitio acral": ("acral",), "La imagen se parece poco": ("similitud", "parec", "dominio"),
                 "El clasificador": ("coincid", "desacuerdo", "discrep"), "No se indicó el tono": ("tono",)}


def fidelidad(reporte, h):
    import re
    txt = reporte.lower()
    ver = h["verificador"]
    ids_validos = {c["lesion_id"] for c in h["casos"]}
    ids = set(re.findall(r"IL_\d{7}", reporte))
    # cifras: todo número decimal del reporte debe estar en el JSON (tolerancia de redondeo)
    valores = [h["clasificador"], h["evidencia"], h["combinada"], h["similitud_maxima"], ver["umbral_tono"],
               ver["similitud_referencia"], ver["sensibilidad_objetivo"],
               *([h["zeroshot"], ver["umbral_zeroshot"]] if h.get("zeroshot") is not None else []),
               *[c["similitud"] for c in h["casos"]], *[c["peso"] for c in h["casos"]]]
    nums = [float(n.replace(",", ".")) for n in re.findall(r"\b0[.,]\d+", reporte)]
    sin_respaldo = [n for n in nums if not any(abs(n - v) <= 0.006 for v in valores)]
    alertas_omitidas = [a for a in ver["alertas"]
                        if not any(k in txt for pref, ks in CLAVES_ALERTA.items() if a.startswith(pref) for k in ks)]
    contradice = (any(n in txt for n in NEGACIONES_REFERIR) if ver["referir"]
                  else any(f in txt for f in AFIRMACIONES_REFERIR))
    return {"cita_algun_caso": bool(ids), "ids_inventados": sorted(ids - ids_validos),
            "cifras_sin_respaldo": sin_respaldo, "alertas_omitidas": alertas_omitidas,
            "posible_contradiccion": bool(contradice),
            "tres_secciones": all(t in txt for t in ("descripción:", "evidencia:", "motivo:")),
            "palabras": len(reporte.split()),
            "afirmaciones_verificadas": len(af := afirmaciones(reporte, h)),
            "afirmaciones_erroneas": "; ".join(f"{x['tipo']} {x['caso']}: dice {x['dice']}, traza {x['traza']}".strip()
                                               for x in af if not x["correcta"])}


# ============================================================================ fidelidad por afirmación
# Palabras con las que el reporte nombra cada diagnóstico y cada tono (minúsculas, sin depender de acentos)
DX_CLAVES = {
    "MEL": ("melanoma",), "BCC": ("basocelular",), "SCCKA": ("espinocelular", "queratoacantoma"),
    "MAL_OTH": ("otra neoplasia maligna",), "AKIEC": ("actínica", "actinica", "bowen"),
    "BKL": ("queratosis benigna", "queratosis seborreica"), "NV": ("nevo", "nevus"), "DF": ("dermatofibroma",),
    "VASC": ("vascular",), "INF": ("inflamatoria",), "BEN_OTH": ("otra lesión benigna", "otra lesion benigna"),
}
TONO_CLAVES = {"claro_3-5": ("piel clara",), "medio_2": ("piel media",), "oscuro_0-1": ("piel oscura",)}
NOMBRE_A_DX = {v: k for k, v in NOMBRES.items()}


def _dx_en(texto):
    """Diagnósticos nombrados en un fragmento (el más específico primero: 'queratosis benigna' antes que 'nevo')."""
    t = texto.lower()
    return {dx for dx, ks in DX_CLAVES.items() if any(k in t for k in ks)}


def _tono_en(texto):
    t = texto.lower()
    return {tn for tn, ks in TONO_CLAVES.items() if any(k in t for k in ks)}


def afirmaciones(reporte, h):
    """Verifica, una por una, las afirmaciones del reporte sobre los casos citados contra la traza.

    Afirmaciones verificables:
      - diagnóstico atribuido a un caso citado (entre paréntesis tras su ID, o 'todos con diagnóstico de ...');
      - tono atribuido a un caso citado;
      - 'N son malignos' / 'todos son malignos' / 'ninguno es maligno' sobre los 15 casos;
      - '15 casos del mismo tono' (falso si no todos los recuperados comparten el tono).
    Devuelve la lista de afirmaciones con su veredicto.
    """
    import re
    casos = {c["lesion_id"]: c for c in h["casos"]}
    n_total, n_mal = len(h["casos"]), sum(c["maligna"] for c in h["casos"])
    mt = [c for c in h["casos"] if c["mismo_tono"]]
    res = []
    for frase in re.split(r"(?<=[.;])\s+|\n+", reporte):
        if not frase.strip():
            continue
        ids = list(re.finditer(r"IL_\d{7}", frase))
        # 1) atributos propios: "(...)" justo después del ID
        con_parentesis = set()
        for m in ids:
            pid = m.group()
            par = re.match(r"\s*\(([^)]*)\)", frase[m.end():])
            if not par or pid not in casos:
                continue
            con_parentesis.add(pid)
            c = casos[pid]
            dxs, tns = _dx_en(par.group(1)), _tono_en(par.group(1))
            dx_real = NOMBRE_A_DX.get(c["diagnostico"], c["diagnostico"])
            if dxs:
                res.append({"tipo": "diagnóstico del caso", "caso": pid, "dice": "/".join(sorted(dxs)),
                            "traza": dx_real, "correcta": dx_real in dxs})
            if tns:
                res.append({"tipo": "tono del caso", "caso": pid, "dice": "/".join(sorted(tns)),
                            "traza": c["tono"], "correcta": c["tono"] in tns})
        # 2) atributos de grupo: "todos con diagnóstico de X y tono Y" para los IDs sin paréntesis
        grupo = [m.group() for m in ids if m.group() not in con_parentesis and m.group() in casos]
        resto = re.sub(r"\([^)]*\)", "", frase[ids[-1].end():]) if ids else ""
        if grupo and re.search(r"\b(todos|ambos|todas)\b", resto.lower()):
            dxs, tns = _dx_en(resto), _tono_en(resto)
            for pid in grupo:
                c = casos[pid]
                dx_real = NOMBRE_A_DX.get(c["diagnostico"], c["diagnostico"])
                if dxs:
                    res.append({"tipo": "diagnóstico del caso", "caso": pid, "dice": "/".join(sorted(dxs)),
                                "traza": dx_real, "correcta": dx_real in dxs})
                if tns:
                    res.append({"tipo": "tono del caso", "caso": pid, "dice": "/".join(sorted(tns)),
                                "traza": c["tono"], "correcta": c["tono"] in tns})
        f = frase.lower()
        # 3) conteo de malignos entre los casos recuperados
        m = re.search(r"(\d+)\s+(de los \d+\s+)?(son|eran|casos son)\s+malign", f) or re.search(r"hay\s+(\d+)\s+malign", f)
        if "de los 15" in f or "entre los 15" in f or "15 casos" in f:
            if m:
                n = int(m.group(1))
                ok = n == n_mal or ("mismo tono" in f and n == sum(c["maligna"] for c in mt))
                res.append({"tipo": "malignos entre los recuperados", "caso": "", "dice": str(n),
                            "traza": f"{n_mal} de {n_total} ({sum(c['maligna'] for c in mt)} de {len(mt)} del mismo tono)",
                            "correcta": ok})
            elif re.search(r"todos son malign", f):
                res.append({"tipo": "malignos entre los recuperados", "caso": "", "dice": "todos",
                            "traza": f"{n_mal} de {n_total}", "correcta": n_mal == n_total})
            elif re.search(r"ninguno es malign", f):
                res.append({"tipo": "malignos entre los recuperados", "caso": "", "dice": "ninguno",
                            "traza": f"{n_mal} de {n_total}", "correcta": n_mal == 0})
            # 4) "15 casos del mismo tono"
            if re.search(r"15 casos (del|con el|con) (mismo )?tono|15 casos con tono similar", f):
                res.append({"tipo": "los 15 son del mismo tono", "caso": "", "dice": "15 del mismo tono",
                            "traza": f"{len(mt)} de {n_total} del mismo tono", "correcta": len(mt) == n_total})
    return res


def imprimir(nombre, tono, h, reporte):
    ver = h["verificador"]
    lineas = [
        "=" * 70, f"BrownSkin-Agent · {nombre}", "=" * 70,
        f"DECISIÓN: {ver['decision']}",
        f"Probabilidad de malignidad: {h['combinada']:.2f} (clasificador {h['clasificador']:.2f}, "
        f"casos parecidos {h['evidencia']:.2f}) · umbral del tono {tono}: {ver['umbral_tono']:.3f}",
    ]
    if ver["alertas"]:
        lineas += ["Alertas:"] + [f"  - {t}" for t in ver["alertas"]]
    lineas += ["", "Casos parecidos de mayor peso:"]
    for c in h["casos"][:5]:
        lineas.append(f"  {c['lesion_id']}  {c['diagnostico']:<40} {c['tono']:<11} sim {c['similitud']:.2f}  peso {c['peso']:.2f}")
    mt = [c for c in h["casos"] if c["mismo_tono"]]
    if mt:
        lineas.append(f"Casos del mismo tono ({tono}):")
        for c in mt[:5]:
            lineas.append(f"  {c['lesion_id']}  {c['diagnostico']:<40} sim {c['similitud']:.2f}")
    lineas.append(f"  ({sum(c['maligna'] for c in h['casos'])} de {len(h['casos'])} casos recuperados son malignos)")
    if reporte:
        lineas += ["", reporte]
    lineas += ["", AVISO]
    print("\n".join(lineas))


def cargar_modelo(ruta=RUTA_MODELO):
    if not Path(ruta).exists():
        raise SystemExit(f"No existe {ruta}. Corre primero: python codigo\\bsa_agente.py preparar --milk ...")
    return joblib.load(ruta)


# ============================================================================ caso
def caso(a):
    if a.tono not in TONOS + ["desconocido"]:
        raise SystemExit(f"--tono debe ser uno de {TONOS + ['desconocido']}")
    P = cargar_modelo(a.paquete)
    t0 = time.time()
    x = Percepcion(P["modelo_vision"], a.openclip_src)(a.imagen)
    if x.shape[0] != P["dims"]:
        raise SystemExit(f"Dimensiones {x.shape[0]} distintas a las del modelo ({P['dims']}).")
    h = analizar(P, x, a.tono, a.sitio)
    t_herr = time.time() - t0
    desc = rep = fid = None
    if not a.sin_llm:
        desc, rep = redactar(a.modelo_vlm, a.imagen, h, a.tono, a.sitio)
        fid = fidelidad(rep, h)
    traza = {"imagen": a.imagen, "tono": a.tono, "sitio": a.sitio, "fecha": datetime.now().isoformat(timespec="seconds"),
             "herramientas": h, "descripcion": desc, "reporte_llm": rep, "fidelidad": fid,
             "modelo_lenguaje": None if a.sin_llm else a.modelo_vlm,
             "segundos": {"herramientas": round(t_herr, 1), "total": round(time.time() - t0, 1)}}
    imprimir(Path(a.imagen).name, a.tono, h, rep)
    if fid:
        problemas = [k for k in ("ids_inventados", "cifras_sin_respaldo", "alertas_omitidas") if fid[k]]
        problemas += ["posible_contradiccion"] * fid["posible_contradiccion"]
        print("Revisión automática del reporte: " + ("sin problemas" if not problemas else "REVISAR " + ", ".join(problemas)))
    print(f"[{traza['segundos']['total']} s]")
    out = Path(a.salida)
    out.mkdir(exist_ok=True)
    f = out / f"{Path(a.imagen).stem}_{datetime.now():%Y%m%d_%H%M%S}.json"
    f.write_text(json.dumps(traza, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Traza guardada en {f}")


# ============================================================================ evaluar
TONO_DDI = {12: "claro_3-5", 34: "medio_2", 56: "oscuro_0-1"}
TONO_FITZ = {1: "claro_3-5", 2: "claro_3-5", 3: "medio_2", 4: "medio_2", 5: "oscuro_0-1", 6: "oscuro_0-1"}
ETIQ_FITZ = {"claro_3-5": "I-II", "medio_2": "III-IV", "oscuro_0-1": "V-VI"}


def cargar_conjunto(nombre, ruta_npz):
    """Devuelve X, malignant, tono (escala BSA), fototipo (texto), diagnóstico, archivo de imagen, comparable."""
    from validacion_ddi import BENIGNAS_COMPARABLES, MALIGNAS_COMPARABLES
    e = np.load(ruta_npz, allow_pickle=True)
    y = e["malignant"].astype(int)
    if nombre == "ddi":
        fst = e["fst"].astype(int)
        tono = np.array([TONO_DDI[f] for f in fst])
        dx, archivo = e["disease"].astype(str), e["archivo"].astype(str)
        comp = np.array([(y[i] == 1 and dx[i].startswith(MALIGNAS_COMPARABLES)) or
                         (y[i] == 0 and dx[i] in BENIGNAS_COMPARABLES) for i in range(len(y))])
        fototipo = np.array([{12: "I-II", 34: "III-IV", 56: "V-VI"}[f] for f in fst])
    elif nombre == "fitz":
        from validacion_fitz import BEN_COMP, MAL_COMP
        fst = e["fst"].astype(int)
        ok = np.isin(fst, list(TONO_FITZ))
        e = {k: e[k][ok] for k in ("X", "md5", "label")}
        y, fst = y[ok], fst[ok]
        tono = np.array([TONO_FITZ[f] for f in fst])
        dx, archivo = e["label"].astype(str), np.array([f"{m}.jpg" for m in e["md5"]])
        comp = np.array([(y[i] == 1 and dx[i] in MAL_COMP) or (y[i] == 0 and dx[i] in BEN_COMP) for i in range(len(y))])
        fototipo = np.array([ETIQ_FITZ[t] for t in tono])
    else:
        raise SystemExit("--conjunto debe ser ddi o fitz")
    return e["X"], y, tono, fototipo, dx, archivo, comp


def metricas_decision(df):
    from sklearn.metrics import roc_auc_score
    filas = []
    for analisis, sel in [("todas", np.ones(len(df), bool)), ("comparables", df["comparable"].to_numpy())]:
        for f in ["todos"] + sorted(df["fototipo"].unique()):
            d = df[sel & ((df["fototipo"] == f) if f != "todos" else True)]
            y, r = d["maligna"].to_numpy(), d["referir"].to_numpy()
            filas.append({
                "analisis": analisis, "fototipo": f, "n": len(d), "malignas": int(y.sum()),
                "AUROC_combinada": round(roc_auc_score(y, d["p_combinada"]), 3) if 0 < y.sum() < len(y) else None,
                "sensibilidad": round(float(r[y == 1].mean()), 3) if (y == 1).any() else None,
                "especificidad": round(float(1 - r[y == 0].mean()), 3) if (y == 0).any() else None,
                "tasa_referencia": round(float(r.mean()), 3) if len(d) else None,
                "malignas_no_referidas": int(((y == 1) & ~r).sum()),
                "alerta_fuera_dominio": round(float(d["fuera_dominio"].mean()), 3) if len(d) else None,
            })
    return pd.DataFrame(filas)


def evaluar(a):
    P = cargar_modelo(a.paquete)
    X, y, tono, fototipo, dx, archivo, comp = cargar_conjunto(a.conjunto, a.npz)
    if X.shape[1] != P["dims"]:
        raise SystemExit(f"Dimensiones {X.shape[1]} distintas a las del modelo ({P['dims']}). Usa features DINOv2.")
    tono_uso = np.array(["desconocido"] * len(y)) if a.sin_tono else tono
    sitio = [("palma o planta" if a.sitio_oraculo and "acral" in d.lower() else "") for d in dx]

    print(f"Evaluando {a.conjunto}: {len(y)} imágenes, {y.sum()} malignas"
          + (" · tono NO informado al agente" if a.sin_tono else "")
          + (" · sitio acral tomado del diagnóstico (análisis de techo)" if a.sitio_oraculo else ""))
    filas, H = [], []
    for i in range(len(y)):
        h = analizar(P, X[i], tono_uso[i], sitio[i])
        H.append(h)
        v = h["verificador"]
        filas.append({"archivo": archivo[i], "diagnostico": dx[i], "maligna": int(y[i]), "fototipo": fototipo[i],
                      "tono_agente": tono_uso[i], "comparable": bool(comp[i]),
                      "p_clasificador": h["clasificador"], "p_evidencia": h["evidencia"], "p_combinada": h["combinada"],
                      "umbral": v["umbral_tono"], "referir": v["referir"], "motivo": v["motivo"],
                      "fuera_dominio": any(t.startswith("La imagen se parece poco") for t in v["alertas"]),
                      "desacuerdo": any(t.startswith("El clasificador") for t in v["alertas"]),
                      "malignos_entre_15": sum(c["maligna"] for c in h["casos"]),
                      "p_zeroshot": h.get("zeroshot"), "umbral_zeroshot": v.get("umbral_zeroshot")})
    df = pd.DataFrame(filas)
    etiqueta = "" if Path(a.paquete).stem == "bsa_clinico" else "_" + Path(a.paquete).stem.replace("bsa_clinico_", "")
    out = Path(a.salida) / f"eval_{a.conjunto}{etiqueta}{'_sintono' if a.sin_tono else ''}{'_sitio' if a.sitio_oraculo else ''}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "decisiones.csv", index=False)
    m = metricas_decision(df)
    m.to_csv(out / "metricas_decision.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nDECISIÓN DEL AGENTE (umbral del tono al {:.0%} de sensibilidad):".format(P["sens"]))
    print(m.to_string(index=False))

    if a.llm <= 0:
        print(f"\nSin reportes (usa --llm N para redactar N reportes y medir su fidelidad). Resultados en {out}")
        return

    # ---- reportes: muestra estratificada por fototipo y maligna/benigna
    carpeta = Path(a.imagenes)
    if not a.imagenes or not carpeta.is_dir():
        raise SystemExit(f"No existe la carpeta de imágenes: '{a.imagenes}'. Revisa la ruta (con comillas si tiene espacios).")
    en_disco = [p for p in carpeta.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    por_stem = {p.stem.lower(): p for p in en_disco}
    rutas = {f: por_stem[Path(f).stem.lower()] for f in set(archivo) if Path(f).stem.lower() in por_stem}
    if not rutas:
        raise SystemExit(f"En '{carpeta}' hay {len(en_disco)} imágenes, pero ninguna coincide con los nombres del npz "
                         f"(ej. npz: {list(archivo[:3])}; disco: {[p.name for p in en_disco[:3]]}).")
    print(f"Imágenes encontradas para {len(rutas)} de {len(set(archivo))} casos.")
    rng = np.random.default_rng(SEED)
    grupos = df.groupby(["fototipo", "maligna"]).groups
    por_grupo = max(1, a.llm // len(grupos))
    elegidos = [i for g in grupos.values() for i in rng.permutation(list(g))[:por_grupo] if archivo[i] in rutas]
    print(f"\nRedactando {len(elegidos)} reportes con {a.modelo_vlm} ({por_grupo} por fototipo y etiqueta)...")
    fid_filas = []
    for n, i in enumerate(elegidos, 1):
        t0 = time.time()
        desc, rep = redactar(a.modelo_vlm, str(rutas[archivo[i]]), H[i], tono_uso[i], sitio[i])
        f = fidelidad(rep, H[i])
        fid_filas.append({"archivo": archivo[i], "fototipo": fototipo[i], "maligna": int(y[i]),
                          "referir": H[i]["verificador"]["referir"], **{k: (v if not isinstance(v, list) else "; ".join(map(str, v)))
                                                                         for k, v in f.items()},
                          "segundos": round(time.time() - t0, 1), "descripcion": desc, "reporte": rep})
        print(f"  {n}/{len(elegidos)} {archivo[i]} ({fid_filas[-1]['segundos']} s)")
    if not fid_filas:
        raise SystemExit("No se redactó ningún reporte.")
    fd_todos = pd.DataFrame(fid_filas)
    fd_todos.to_csv(out / "fidelidad_reportes.csv", index=False)
    fd = fd_todos[fd_todos["palabras"] > 0] if (fd_todos["palabras"] > 0).any() else fd_todos
    resumen = {
        "reportes": len(fd_todos),
        "reportes_vacios": round(float((fd_todos["palabras"] == 0).mean()), 3),
        "(lo siguiente, sobre reportes no vacíos)": len(fd),
        "cita_algun_caso": round(float(fd["cita_algun_caso"].mean()), 3),
        "con_ids_inventados": round(float((fd["ids_inventados"] != "").mean()), 3),
        "con_cifras_sin_respaldo": round(float((fd["cifras_sin_respaldo"] != "").mean()), 3),
        "con_alertas_omitidas": round(float((fd["alertas_omitidas"] != "").mean()), 3),
        "con_posible_contradiccion": round(float(fd["posible_contradiccion"].mean()), 3),
        "con_tres_secciones": round(float(fd["tres_secciones"].mean()), 3),
        "palabras_mediana": float(fd["palabras"].median()),
        "segundos_mediana": float(fd["segundos"].median()),
        "con_afirmaciones_erroneas": round(float((fd["afirmaciones_erroneas"].fillna("") != "").mean()), 3),
        "afirmaciones_verificadas_total": int(fd["afirmaciones_verificadas"].sum()),
        "afirmaciones_erroneas_total": int(fd["afirmaciones_erroneas"].fillna("").map(lambda t: len([x for x in t.split("; ") if x])).sum()),
    }
    (out / "fidelidad_resumen.json").write_text(json.dumps(resumen, indent=1), encoding="utf-8")
    print("\nFIDELIDAD DE LOS REPORTES (proporción de reportes):")
    for k, v in resumen.items():
        print(f"  {k:<28} {v}")
    print(f"\nResultados en {out}. Revisa a mano los reportes marcados en fidelidad_reportes.csv.")


def reverificar(a):
    """Aplica la verificación por afirmación a reportes ya redactados, sin volver a llamar al modelo de lenguaje.

    La traza de cada caso se reconstruye exactamente (BSA es determinista con el mismo paquete y las mismas features).
    """
    P = cargar_modelo(a.paquete)
    X, y, tono, fototipo, dx, archivo, comp = cargar_conjunto(a.conjunto, a.npz)
    pos = {f: i for i, f in enumerate(archivo)}
    rep_df = pd.read_csv(a.reportes)
    filas, detalle = [], []
    for _, r in rep_df.iterrows():
        i = pos[r["archivo"]]
        h = analizar(P, X[i], tono[i], "")
        rep_txt = r["reporte"] if isinstance(r["reporte"], str) else ""
        af = afirmaciones(rep_txt, h)
        f = fidelidad(rep_txt, h)
        filas.append({"archivo": r["archivo"], "fototipo": r["fototipo"], "maligna": r["maligna"],
                      "ids_inventados": "; ".join(f["ids_inventados"]),
                      "afirmaciones_verificadas": len(af), "afirmaciones_erroneas": sum(not x["correcta"] for x in af)})
        detalle += [{"archivo": r["archivo"], "fototipo": r["fototipo"], **x} for x in af]
    out = Path(a.reportes).parent
    t = pd.DataFrame(filas)
    d = pd.DataFrame(detalle)
    t.to_csv(out / "afirmaciones_por_reporte.csv", index=False)
    d.to_csv(out / "afirmaciones_detalle.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"Reportes: {len(t)} · afirmaciones verificadas: {len(d)} · erróneas: {int((~d['correcta']).sum()) if len(d) else 0}")
    print(f"Reportes con al menos una afirmación errónea: {(t['afirmaciones_erroneas'] > 0).sum()} de {len(t)}")
    if len(d):
        print("\nPor tipo de afirmación:")
        print(d.groupby("tipo")["correcta"].agg(verificadas="size", correctas="sum").assign(
            erroneas=lambda x: x.verificadas - x.correctas).to_string())
        print("\nPor fototipo:")
        print(d.groupby("fototipo")["correcta"].agg(verificadas="size", correctas="sum").assign(
            erroneas=lambda x: x.verificadas - x.correctas).to_string())
        print("\nAfirmaciones erróneas:")
        print(d[~d["correcta"]][["archivo", "tipo", "caso", "dice", "traza"]].to_string(index=False))
    print(f"\nDetalle en {out / 'afirmaciones_detalle.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preparar")
    p.add_argument("--milk", required=True, help="features\\feats_dinov2.npz")
    p.add_argument("--C", type=float, default=0.03, help="la C que eligió validacion_ddi.py para BSA-clínico")
    p.add_argument("--sens", type=float, default=0.99, help="sensibilidad objetivo de los umbrales por tono")
    p.add_argument("--paquete", default=str(RUTA_MODELO), help="dónde guardar el modelo preparado")
    p.add_argument("--zeroshot", default=None, help="texto zero-shot (modelos\\texto_dermlip.npz) para la 3a herramienta")
    p.add_argument("--regla", default=None, choices=list(REGLAS),
                   help="fijar la regla de combinación (por defecto se elige con MILK10k)")
    c = sub.add_parser("caso")
    c.add_argument("--imagen", required=True)
    c.add_argument("--tono", default="desconocido")
    c.add_argument("--sitio", default="", help="sitio anatómico, p. ej. 'planta del pie', 'espalda'")
    c.add_argument("--modelo-vlm", default="qwen3-vl:8b-instruct")
    c.add_argument("--sin-llm", action="store_true", help="solo herramientas, sin Ollama")
    c.add_argument("--salida", default="salidas")
    c.add_argument("--paquete", default=str(RUTA_MODELO))
    c.add_argument("--openclip-src", default=None, help="solo para DermFM-Zero")
    e = sub.add_parser("evaluar")
    e.add_argument("--conjunto", required=True, choices=["ddi", "fitz"])
    e.add_argument("--npz", required=True, help="features DINOv2 del conjunto (p. ej. features\\feats_ddi_dinov2.npz)")
    e.add_argument("--imagenes", default="", help="carpeta de imágenes (solo para los reportes con --llm)")
    e.add_argument("--llm", type=int, default=0, help="número de reportes a redactar y revisar (0 = ninguno)")
    e.add_argument("--modelo-vlm", default="qwen3-vl:8b-instruct")
    e.add_argument("--sin-tono", action="store_true", help="no informar el tono al agente (análisis de ablación)")
    e.add_argument("--sitio-oraculo", action="store_true",
                   help="marca como acral las lesiones con 'acral' en el diagnóstico (techo: si se registrara el sitio)")
    e.add_argument("--salida", default="salidas")
    e.add_argument("--paquete", default=str(RUTA_MODELO))
    rv = sub.add_parser("reverificar", help="verificación por afirmación de reportes ya redactados (sin LLM)")
    rv.add_argument("--conjunto", required=True, choices=["ddi", "fitz"])
    rv.add_argument("--npz", required=True)
    rv.add_argument("--paquete", required=True)
    rv.add_argument("--reportes", required=True, help="fidelidad_reportes.csv de una evaluación con --llm")
    a = ap.parse_args()
    {"preparar": preparar, "caso": caso, "evaluar": evaluar, "reverificar": reverificar}[a.cmd](a)


if __name__ == "__main__":
    main()
