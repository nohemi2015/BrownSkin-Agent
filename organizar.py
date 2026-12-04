"""Acomoda los archivos que ya tienes en C:\\proyecto_agentes en la estructura del repositorio.

No borra nada: solo MUEVE, y deja un registro (movimientos_organizar.csv) para poder deshacerlo.

    python organizar.py              -> muestra qué movería (no toca nada)
    python organizar.py --aplicar    -> mueve
    python organizar.py --deshacer   -> regresa todo a su lugar original
"""
import argparse
import csv
import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
REGISTRO = RAIZ / "movimientos_organizar.csv"

SCRIPTS = {"make_split.py", "baseline_fase1.py", "recalibracion_tono.py", "fusion_metadatos.py",
           "agente_evidencia.py", "verificador.py", "desacuerdo_modalidad.py", "validacion_ddi.py",
           "memoria_ddi.py", "validacion_ddi2.py", "validacion_pad.py", "validacion_fitz.py"}
SPLITS = {"milk10k_split_por_lesion.csv", "train.csv", "val.csv", "test.csv"}
# carpetas de resultados que crearon las corridas anteriores
RESULTADOS = {"resultados", "recalibracion", "fusion", "evidencia", "verificador", "modalidad",
              "validacion_ddi", "memoria_ddi", "validacion_ddi2", "validacion_pad", "validacion_fitz"}
DATASETS = ("milk10k", "ddi", "pad", "fitzpatrick", "brown", "ham10000", "isic")


def plan():
    movs = []
    for p in sorted(RAIZ.iterdir()):
        n = p.name
        if p.is_file() and n.lower().endswith(".npz"):
            movs.append((p, RAIZ / "features" / n))
        elif p.is_file() and n in SCRIPTS:
            # la versión vigente ya está en codigo/; la vieja se guarda aparte
            movs.append((p, RAIZ / "_scripts_anteriores" / n))
        elif p.is_file() and n in SPLITS:
            movs.append((p, RAIZ / "splits" / n))
        elif p.is_dir() and (n in RESULTADOS or n.startswith("resultados_")):
            movs.append((p, RAIZ / "resultados" / "_corridas_anteriores" / n))
        elif p.is_dir() and n.lower().startswith(DATASETS) and n.lower() != "datos":
            movs.append((p, RAIZ / "datos" / n))
    # nunca mover una carpeta dentro de sí misma (p. ej. la "resultados" nueva)
    return [(o, d) for o, d in movs if o != d and o not in d.parents]


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--aplicar", action="store_true")
    g.add_argument("--deshacer", action="store_true")
    a = ap.parse_args()

    if a.deshacer:
        if not REGISTRO.exists():
            print("No hay registro de movimientos.")
            return
        filas = list(csv.reader(REGISTRO.open(encoding="utf-8")))[1:]
        for origen, destino in reversed(filas):
            if Path(destino).exists() and not Path(origen).exists():
                shutil.move(destino, origen)
                print(f"regresado: {destino} -> {origen}")
        REGISTRO.unlink()
        return

    movs = plan()
    if not movs:
        print("Nada que mover: la carpeta ya está organizada.")
        return
    hechos = []
    for o, d in movs:
        if d.exists():
            print(f"OMITIDO (ya existe el destino): {o.name} -> {d.relative_to(RAIZ)}")
            continue
        print(f"{'MOVIENDO' if a.aplicar else 'movería'}: {o.name} -> {d.relative_to(RAIZ)}")
        if a.aplicar:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(o), str(d))
            hechos.append((str(o), str(d)))
    if a.aplicar:
        nuevo = not REGISTRO.exists()
        with REGISTRO.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if nuevo:
                w.writerow(["origen", "destino"])
            w.writerows(hechos)
        print(f"\n{len(hechos)} elementos movidos. Para deshacer: python organizar.py --deshacer")
        print("Si moviste carpetas de datos, revisa las rutas en rutas.bat.")
    else:
        print("\nNo se movió nada. Si te parece bien: python organizar.py --aplicar")


if __name__ == "__main__":
    main()
