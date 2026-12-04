"""Prueba rápida: ¿el modelo de lenguaje con visión (Ollama) describe una foto de lesión?

Uso (en cmd, con Ollama abierto):
    python codigo\\probar_vlm.py --imagen RUTA\\A\\UNA\\FOTO.jpg
    python codigo\\probar_vlm.py --imagen RUTA\\A\\UNA\\FOTO.jpg --modelo qwen3-vl:32b
"""
import argparse
import time

import ollama

PROMPT = (
    "Eres un asistente de dermatología. Describe la lesión cutánea de la imagen usando "
    "términos morfológicos: tipo de lesión, color(es), bordes, simetría, superficie y "
    "cualquier estructura visible. No des un diagnóstico. Responde en español, en 5 viñetas cortas."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagen", required=True)
    ap.add_argument("--modelo", default="qwen3-vl:8b-instruct")
    a = ap.parse_args()

    t0 = time.time()
    r = ollama.chat(
        model=a.modelo,
        messages=[{"role": "user", "content": PROMPT, "images": [a.imagen]}],
        options={"temperature": 0},  # respuestas repetibles
    )
    print(r["message"]["content"])
    print(f"\n[{a.modelo}] {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
