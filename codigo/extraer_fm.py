"""Extrae features con un modelo fundacional de DERMATOLOGÍA (open_clip, Hugging Face) y las guarda
con el MISMO formato y el MISMO orden que las features DINOv2 que ya existen. Así, todos los scripts
(validacion_*.py, bsa_agente.py) funcionan igual: solo se cambia el archivo .npz.

Modelos (acceso gratuito para investigación no comercial; aceptar las condiciones en Hugging Face y
correr una vez `hf auth login`). Ambos necesitan la copia de open_clip de los autores (--openclip-src):
  hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256   (PanDerm-Base)  --openclip-src Derm1M\\src
  hf-hub:redlessone/DermFM-Zero                          (sucesor de PanDerm, 2026) --openclip-src DermFM-Zero\\src

Uso (cmd, desde C:\\proyecto_agentes):
  python codigo\\extraer_fm.py --conjunto milk --ref features\\feats_dinov2.npz --csv splits\\milk10k_split_por_lesion.csv --imagenes "MILK10K" --openclip-src Derm1M\\src --out features\\feats_milk_dermlip.npz
  python codigo\\extraer_fm.py --conjunto ddi  --ref features\\feats_ddi_dinov2.npz  --imagenes "DDI dataset\\DDI dataset" --modelo ... --out features\\feats_ddi_dermlip.npz
  python codigo\\extraer_fm.py --conjunto ddi2 --ref features\\feats_ddi2_dinov2.npz --imagenes "DDI2 dataset" --openclip-src Derm1M\\Derm1M-main\\src --out features\\feats_ddi2_dermlip.npz
  python codigo\\extraer_fm.py --conjunto pad  --ref features\\feats_pad_dinov2.npz  --imagenes "6. PAD-UFES-20" --openclip-src Derm1M\\Derm1M-main\\src --out features\\feats_pad_dermlip.npz
  python codigo\\extraer_fm.py --conjunto fitz --ref features\\feats_fitz_dinov2.npz --imagenes "Fitzpatrick17k\\Fitzpatrick17k dataset" --modelo ... --out features\\feats_fitz_dermlip.npz

--ref es el .npz DINOv2 del mismo conjunto: de ahí se toman el orden de las imágenes y las etiquetas.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def cargar_modelo(nombre, openclip_src=None):
    if openclip_src:  # DermLIP-PanDerm y DermFM-Zero necesitan la copia de open_clip de su repositorio
        sys.path.insert(0, str(Path(openclip_src).resolve()))
    import open_clip
    import torch
    print(f"open_clip cargado desde: {Path(open_clip.__file__).parent}")
    try:
        # La configuración publicada de DermLIP-PanDerm trae una ruta local de los autores
        # ("pretrain_path": "/mnt/hdd/...") para el codificador visual. Esa ruta no existe en otra
        # computadora; se ignora, porque los pesos completos se cargan después desde Hugging Face.
        import open_clip.factory as fac
        if hasattr(fac, "call_PanDerm_base_visual"):
            original = fac.call_PanDerm_base_visual
            fac.call_PanDerm_base_visual = lambda ruta, linear_prob=False: original(None, linear_prob=linear_prob)
    except ImportError:
        pass
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(nombre)
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"Modelo {nombre} en {dev}; parámetros entrenables: {sum(p.requires_grad for p in model.parameters())}")
    return model, preprocess, dev


def imagenes_del_conjunto(conjunto, ref, csv, carpeta):
    """Lista de rutas en el MISMO orden que las filas del .npz de referencia.
    En MILK10k devuelve dos listas (clínica, dermatoscópica) porque cada fila es una lesión."""
    r = np.load(ref, allow_pickle=True)
    todas = {}
    for p in Path(carpeta).rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            todas.setdefault(p.name, p)
            todas.setdefault(p.stem, p)

    def buscar(nombres):
        falta = [n for n in nombres if n not in todas]
        if falta:
            raise SystemExit(f"Faltan {len(falta)} imágenes (ej. {falta[:3]}). Revisa --imagenes.")
        return [todas[n] for n in nombres]

    if conjunto == "milk":
        df = pd.read_csv(csv)
        df["mod"] = np.where(df["image_type"].str.startswith("dermoscopic"), "derm", "clin")
        piv = df.pivot(index="lesion_id", columns="mod", values="isic_id").loc[r["lesion_id"].astype(str)]
        return [buscar(list(piv["clin"])), buscar(list(piv["derm"]))], r
    if conjunto == "ddi":
        return [buscar(list(r["archivo"].astype(str)))], r
    if conjunto == "fitz":
        return [buscar([f"{m}.jpg" for m in r["md5"].astype(str)])], r
    if conjunto == "ddi2":  # el nombre puede venir con o sin "_cropped"
        nombres = []
        for f in r["foto"].astype(str):
            f = f.strip()
            nombres.append(next((n for n in (f, f + "_cropped", f.replace("_cropped", "")) if n in todas), f))
        return [buscar(nombres)], r
    if conjunto == "pad":
        return [buscar(list(r["img"].astype(str)))], r
    raise SystemExit("--conjunto debe ser milk, ddi, fitz, ddi2 o pad")


def extraer(model, preprocess, dev, rutas, lote):
    import torch
    from PIL import Image
    salida = []
    t0 = time.time()
    with torch.no_grad(), torch.autocast(dev, enabled=(dev == "cuda")):
        for i in range(0, len(rutas), lote):
            x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in rutas[i:i + lote]]).to(dev)
            salida.append(model.encode_image(x).float().cpu().numpy())
            if (i // lote) % 10 == 0:
                print(f"  {min(i + lote, len(rutas))}/{len(rutas)}  ({time.time() - t0:.0f} s)")
    X = np.concatenate(salida)
    if np.allclose(X.std(axis=0).mean(), 0):
        raise SystemExit("Los embeddings son constantes: algo falló al cargar el modelo.")
    return X


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conjunto", required=True, choices=["milk", "ddi", "fitz", "ddi2", "pad"])
    ap.add_argument("--ref", required=True, help="el .npz DINOv2 del mismo conjunto")
    ap.add_argument("--csv", default="splits/milk10k_split_por_lesion.csv", help="solo para milk")
    ap.add_argument("--imagenes", required=True)
    ap.add_argument("--modelo", default="hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256")
    ap.add_argument("--openclip-src", default=None, help="carpeta src del repositorio de los autores (Derm1M\\src o DermFM-Zero\\src)")
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    listas, ref = imagenes_del_conjunto(a.conjunto, a.ref, a.csv, a.imagenes)
    model, preprocess, dev = cargar_modelo(a.modelo, a.openclip_src)
    X = np.concatenate([extraer(model, preprocess, dev, l, a.lote) for l in listas], axis=1)
    otros = {k: ref[k] for k in ref.files if k not in ("X", "model")}
    np.savez_compressed(a.out, X=X, model=f"openclip:{a.modelo}", **otros)
    print(f"Guardado {a.out}: {X.shape[0]} filas x {X.shape[1]} dimensiones (mismo orden que {a.ref})")


if __name__ == "__main__":
    main()
