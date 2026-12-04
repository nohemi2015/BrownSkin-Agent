"""Descarga MRA-MIDAS desde Redivis (Stanford AIMI): tabla de metadatos e imágenes (3.8 GB).

Requisitos: acceso aprobado en Redivis y `pip install redivis`.
La primera vez se abre el navegador para iniciar sesión en Redivis.

Paso 1, ver las tablas del dataset (no descarga nada):
  python codigo\\descargar_midas.py --dataset ORGANIZACION.DATASET --listar
Paso 2, descargar:
  python codigo\\descargar_midas.py --dataset ORGANIZACION.DATASET --out MIDAS

También puedes pasar la URL del dataset:  --dataset https://stanford.redivis.com/datasets/dpx2-44ejgtftb
ORGANIZACION.DATASET es la referencia del dataset en Redivis, por ejemplo  stanfordaimi.mra_midas
(está en la página del dataset, o en el ejemplo de código Python de "Export"/"API information").
El script elige solo la tabla de metadatos (nombre con "release") y la tabla de archivos (la que tiene archivos).
Si se interrumpe, vuelve a correrlo: no descarga de nuevo lo que ya está.
"""
import argparse
import re
from pathlib import Path

import redivis


def es_tabla_de_archivos(t):
    p = t.properties or {}
    return bool(p.get("isFileIndex")) or "file" in t.name.lower()


def candidatos(texto):
    """Acepta una referencia (dueño.dataset) o la URL de Redivis (…/datasets/dpx2-44ejgtftb)."""
    m = re.search(r"datasets/([a-z0-9]+)-([a-z0-9]+)", texto, re.I)
    if not m:
        return [texto]
    corto, largo = m.group(1), f"{m.group(1)}-{m.group(2)}"
    duenos = ["stanford", "stanfordaimi", "stanford_aimi", "aimi", "stanfordmedicine", "stanford_medicine"]
    nombres = ["mra_midas", "midas", "mra_midas_multimodal_image_dataset_for_ai_based_skin_cancer"]
    return [f"{d}.{n}:{i}" for i in (corto, largo) for d in duenos for n in nombres]


def abrir_dataset(texto):
    ultimo = None
    for ref in candidatos(texto):
        try:
            ds = redivis.dataset(ref)
            return ds, ds.list_tables()
        except Exception as e:  # probamos la siguiente forma de la referencia
            ultimo = e
    raise SystemExit(f"No encontré el dataset con '{texto}'. Último error: {ultimo}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="referencia del dataset, p. ej. stanfordaimi.mra_midas")
    ap.add_argument("--listar", action="store_true", help="solo muestra las tablas")
    ap.add_argument("--tabla-metadatos", default=None, help="nombre de la tabla, si la elección automática falla")
    ap.add_argument("--tabla-archivos", default=None, help="nombre de la tabla, si la elección automática falla")
    ap.add_argument("--out", default="MIDAS")
    ap.add_argument("--solo-metadatos", action="store_true")
    a = ap.parse_args()

    ds, tablas = abrir_dataset(a.dataset.strip())
    print(f"Dataset {ds.qualified_reference}: {len(tablas)} tablas")
    for t in tablas:
        p = t.properties or {}
        print(f"  - {t.name:30s} filas={p.get('numRows')}  archivos={'sí' if es_tabla_de_archivos(t) else 'no'}")
    if a.listar:
        return

    por_nombre = {t.name: t for t in tablas}
    meta_t = por_nombre[a.tabla_metadatos] if a.tabla_metadatos else next(
        (t for t in tablas if "release" in t.name.lower() and not es_tabla_de_archivos(t)), None)
    arch_t = por_nombre[a.tabla_archivos] if a.tabla_archivos else next(
        (t for t in tablas if es_tabla_de_archivos(t)), None)
    if meta_t is None or (arch_t is None and not a.solo_metadatos):
        raise SystemExit("No pude elegir las tablas solo; indícalas con --tabla-metadatos y --tabla-archivos.")

    out = Path(a.out)
    (out / "imagenes").mkdir(parents=True, exist_ok=True)
    meta = meta_t.to_pandas_dataframe()
    meta.to_csv(out / "release_midas.csv", index=False)
    print(f"Metadatos ({meta_t.name}): {len(meta)} filas -> {out / 'release_midas.csv'}")
    if a.solo_metadatos:
        return
    print(f"Descargando imágenes de la tabla {arch_t.name} (3.8 GB; puede tardar)...")
    arch_t.download_files(str(out / "imagenes"), overwrite=False)
    n = sum(1 for p in (out / "imagenes").rglob("*") if p.is_file())
    print(f"Listo: {n} archivos en {out / 'imagenes'}")


if __name__ == "__main__":
    main()
