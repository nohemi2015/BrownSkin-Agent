# BrownSkin-Agent (BSA) — fase 1

Sistema agéntico de apoyo para lesiones cutáneas, enfocado en piel morena y oscura. Es un prototipo de investigación del doctorado en Ciencias y Tecnologías Biomédicas del INAOE. **No es un dispositivo médico ni sirve para diagnosticar.**

La fase 1 construye y pone a prueba las piezas que no usan lenguaje:

- un clasificador sobre DINOv2 congelado;
- umbrales por tono de piel;
- un agente de Evidencia que busca casos parecidos del mismo tono;
- un verificador con abstención.

Se entrena con MILK10k y se valida sin reajustes en cuatro conjuntos externos: DDI, DDI-2, PAD-UFES-20 y Fitzpatrick17k.

## Estructura

```
proyecto_agentes/
├── codigo/                    los 12 scripts (ver tabla abajo)
├── splits/                    partición fija de MILK10k por lesión (70/15/15, semilla 42)
├── features/                  características DINOv2 (.npz); no se suben a GitHub
├── resultados/                una carpeta por paso: 01_baseline … 11_fitz
├── datos/                     conjuntos de imágenes; no se suben (cada uno tiene su licencia)
├── rutas.bat                  rutas a los datos; es lo único que hay que editar
├── extraer_features.bat       imágenes → features (lento, conviene GPU)
├── reproducir_resultados.bat  features → todos los resultados (minutos, sin GPU)
├── organizar.py               acomoda archivos sueltos en esta estructura
├── requirements.txt
└── README.md
```

## Instalación (Windows, cmd)

```
cd C:\proyecto_agentes
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip freeze > requirements_exactos.txt
```

`requirements_exactos.txt` guarda las versiones exactas con las que se obtuvieron los resultados. Inclúyelo en el repositorio y en el material suplementario de los artículos.

## Cómo reproducir

1. **Si ya tienes las features** (`feats_dinov2.npz`, `feats_ddi_dinov2.npz`, `feats_ddi2_dinov2.npz`, `feats_pad_dinov2.npz`, `feats_fitz_dinov2.npz` en `features\`):
   ```
   reproducir_resultados.bat
   ```
2. **Desde las imágenes:** edita `rutas.bat` y luego:
   ```
   extraer_features.bat
   reproducir_resultados.bat
   ```

Al repetir una corrida, las cifras pueden variar en el tercer decimal según la versión de las librerías y el hardware.

> **Prueba interna de MILK10k:** ningún paso usa `test.csv`. Se evalúa **una sola vez**, al final del proyecto, con `baseline_fase1.py train --eval-test`.

## Scripts

| Paso | Script | Qué hace |
|---|---|---|
| — | `make_split.py` | Partición por lesión, estratificada por diagnóstico y grupo de tono |
| — | `baseline_fase1.py extract` | Extrae características con un modelo congelado (DINOv2, EfficientNet o MONET) |
| 1 | `baseline_fase1.py train` | Regresión logística; elige C por log-loss; métricas por tono con IC por bootstrap |
| 2 | `recalibracion_tono.py` | Umbrales por tono fijados con predicciones fuera de pliegue |
| 3 | `fusion_metadatos.py` | Añade edad, sexo y sitio anatómico |
| 4 | `agente_evidencia.py` | kNN con casos del mismo tono; `caso --lesion ID` muestra un caso concreto |
| 5 | `verificador.py` | Reglas de abstención; curva riesgo–cobertura |
| 6 | `desacuerdo_modalidad.py` | Desacuerdo clínica/dermatoscopia como señal de abstención |
| 7 | `validacion_ddi.py` | Validación externa en DDI (fototipos 1–6) |
| 8 | `memoria_ddi.py` | Memoria adaptativa con casos DDI (validación cruzada) |
| 9 | `validacion_ddi2.py` | DDI-2 (población asiática), bootstrap por paciente |
| 10 | `validacion_pad.py` | PAD-UFES-20 (Brasil, fotos de celular), memoria agrupada por paciente |
| 11 | `validacion_fitz.py` | Fitzpatrick17k, neoplasias; agrupa casi-duplicados |

`validacion_ddi.py` contiene las piezas que comparten los pasos 8 a 11: modelo, índice de casos y umbrales. Por eso todos los scripts deben estar en la misma carpeta.

## Resultados principales de la fase 1

- **MILK10k (validación interna):**
  - DINOv2 congelado más regresión logística obtiene un AUROC de 0.869.
  - El agente de Evidencia lo sube a 0.889 y reduce las malignas no detectadas de 26 a 19.
  - Los umbrales por tono cierran la brecha de sensibilidad, a costa de especificidad.
- **DDI:** en piel V–VI el desempeño cae casi al azar (AUROC 0.48).
- **Fitzpatrick17k:** la caída no se repite; en V–VI comparables el AUROC es 0.749, frente a 0.718 en I–II.
- **Comparación por diagnóstico:** la falla de DDI se concentra en el melanoma acral o in situ y en la queratosis seborreica pigmentada en piel oscura. Son presentaciones casi ausentes en MILK10k.
- **PAD-UFES-20:** con el umbral de MILK10k la sensibilidad se mantiene en 92 %, y una memoria con casos locales agrupada por paciente mejora la evidencia en +0.078.
- **Fitzpatrick17k, memoria:** no es interpretable, porque hay demasiadas casi-duplicadas y fotos de una misma página web.

El detalle está en la propuesta y en las hojas de cálculo de cada validación.

## Datos

No se redistribuyen imágenes. Cada conjunto se descarga de su fuente original y está sujeto a su propia licencia:

- MILK10k
- DDI
- DDI-2
- PAD-UFES-20
- Fitzpatrick17k

Para MILK10k, las tablas `train.csv`, `val.csv` y `test.csv` contienen solo identificadores y etiquetas.

## Limitaciones

- Ningún conjunto externo tiene muchos cánceres en piel V–VI. DDI tiene 16 en las categorías comparables.
- Fitzpatrick17k no tiene identificador de paciente y proviene de atlas en línea.
- Las probabilidades no están calibradas para uso clínico.
