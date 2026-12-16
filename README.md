# BrownSkin-Agent (BSA)

Code for the article *"BrownSkin-Agent: a skin-tone-aware agentic system for skin lesion diagnosis support with external validation across six datasets"* (submitted to *Computer Methods and Programs in Biomedicine*).

BSA is an agentic system for skin-lesion triage designed around brown and dark skin. A frozen dermatology foundation model encodes a clinical photograph; a classifier and the retrieval of biopsy-confirmed cases (including cases of the patient's skin tone) are combined by a deterministic rule that decides whether to **refer** the lesion. A local vision–language model only describes the lesion and writes a report, whose claims are verified one by one against the evidence trace.

> **Research prototype. Not a medical device. It must not be used to diagnose or to make clinical decisions.**

---

## Pipeline

```
photo ──► frozen encoder (PanDerm / DermLIP) ──► classifier p_clf ─┐
                                    │                              ├─► max(p_clf, p_evi) ≥ threshold of the tone group ─► REFER / no alarm
                                    └─► 15 most similar confirmed  ┘        (+ acral site ⇒ always refer)
                                        cases (≥5 of the same tone) ─► p_evi
                                                                     │
               alerts: out of distribution · classifier–evidence conflict · unknown tone
                                                                     │
        Qwen3-VL 8B (local, Ollama): lesion description + report  ──► claim-by-claim verification against the trace
```

The language model **never** makes the decision.

## Data

No images, features or labels are included; each dataset has its own licence. Download them from the original sources:

| Dataset | Role in the article | Source |
|---|---|---|
| MILK10K | development (training, thresholds, rule selection) | ISIC Archive |
| DDI | external development set | Stanford AIMI |
| FITZPATRICK17K (neoplasms) | external development set | Groh et al. |
| **MRA-MIDAS** | **final test, run once with the frozen system** | Stanford AIMI / Redivis (data use agreement required) |
| DDI-2 | secondary test | Stanford AIMI |
| PAD-UFES-20 | secondary test | Mendeley Data |

`splits/` contains only the fixed lesion-level split of MILK10K (70/15/15, seed 42). The internal MILK10K test split was not used in any reported experiment.

## Installation (Windows, cmd; tested with Python 3.11 and an NVIDIA RTX 5090)

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

PanDerm/DermLIP features need the authors' version of `open_clip` (repository **Derm1M**; pass its `src` folder with `--openclip-src`) and access to `hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256` on Hugging Face (`hf auth login`). If `pkg_resources` is missing, install `setuptools==69.5.1`.

The report layer needs [Ollama](https://ollama.com) with `ollama pull qwen3-vl:8b-instruct`.

## Reproducing the article

All commands are run from the repository root. Paths to images are examples.

### 1. Features
```
python codigo\baseline_fase1.py extract ...                                   # first stage: DINOv2 (see script help)
python codigo\extraer_fm.py --conjunto milk --ref features\feats_dinov2.npz --imagenes MILK10K --openclip-src Derm1M\src --out features\feats_milk_dermlip.npz
python codigo\extraer_fm.py --conjunto ddi  --ref features\feats_ddi_dinov2.npz  --imagenes "DDI dataset" --openclip-src Derm1M\src --out features\feats_ddi_dermlip.npz
python codigo\extraer_fm.py --conjunto fitz --ref features\feats_fitz_dinov2.npz --imagenes FITZPATRICK17K --openclip-src Derm1M\src --out features\feats_fitz_dermlip.npz
python codigo\extraer_fm.py --conjunto ddi2 --ref features\feats_ddi2_dinov2.npz --imagenes "DDI2 dataset" --openclip-src Derm1M\src --out features\feats_ddi2_dermlip.npz
python codigo\extraer_fm.py --conjunto pad  --ref features\feats_pad_dinov2.npz  --imagenes "PAD-UFES-20" --openclip-src Derm1M\src --out features\feats_pad_dermlip.npz
```

### 2. First stage (DINOv2): Sections 4.1–4.5 of the article
```
reproducir_resultados.bat
```

### 3. Freeze the final system (PanDerm + maximum rule, 99% per-tone thresholds)
```
python codigo\baselines.py dermlip --conjunto ddi --npz features\feats_ddi_dermlip.npz --milk features\feats_milk_dermlip.npz --openclip-src Derm1M\src
python codigo\bsa_agente.py preparar --milk features\feats_milk_dermlip.npz --C 0.03 --sens 0.99 --paquete modelos\bsa_dermlip_r.joblib
```
The combination rule is chosen on out-of-fold MILK10K predictions (worst-tone specificity) and printed.

### 4. Development sets and reports
```
python codigo\bsa_agente.py evaluar --conjunto ddi  --npz features\feats_ddi_dermlip.npz  --paquete modelos\bsa_dermlip_r.joblib
python codigo\bsa_agente.py evaluar --conjunto fitz --npz features\feats_fitz_dermlip.npz --paquete modelos\bsa_dermlip_r.joblib
python codigo\bsa_agente.py evaluar --conjunto ddi  --npz features\feats_ddi_dermlip.npz  --paquete modelos\bsa_dermlip_r.joblib --imagenes "DDI dataset" --llm 60
python codigo\bsa_agente.py reverificar --conjunto ddi --npz features\feats_ddi_dermlip.npz --paquete modelos\bsa_dermlip_r.joblib --reportes salidas\eval_ddi_bsa_dermlip_r\fidelidad_reportes.csv
```

### 5. Final test on MRA-MIDAS (run once)
```
python codigo\descargar_midas.py --dataset https://stanford.redivis.com/datasets/dpx2-44ejgtftb --out MIDAS
python codigo\evaluar_midas.py extraer --csv MIDAS\release_midas.csv --imagenes MIDAS\imagenes --openclip-src Derm1M\src --out features\feats_midas_dermlip.npz
python codigo\evaluar_midas.py evaluar --npz features\feats_midas_dermlip.npz --paquete modelos\bsa_dermlip_r.joblib --zeroshot modelos\texto_dermlip.npz
```
The pre-specified analysis plan (image type, labels, tone mapping, metrics) is written at the top of `evaluar_midas.py`. Secondary analyses: `--distancia 1ft`, `--sin-ak`.

### 6. Secondary tests
```
python codigo\evaluar_secundarios.py --conjunto ddi2 --npz features\feats_ddi2_dermlip.npz --paquete modelos\bsa_dermlip_r.joblib --zeroshot modelos\texto_dermlip.npz
python codigo\evaluar_secundarios.py --conjunto pad  --npz features\feats_pad_dermlip.npz  --paquete modelos\bsa_dermlip_r.joblib --zeroshot modelos\texto_dermlip.npz
```

### 7. Baselines (vision–language models alone)
```
python codigo\baselines.py vlm --conjunto ddi --npz features\feats_ddi_dermlip.npz --imagenes "DDI dataset" --proveedor ollama --modelo qwen3-vl:8b-instruct
python codigo\baselines.py vlm --conjunto ddi --npz features\feats_ddi_dermlip.npz --imagenes "DDI dataset" --proveedor openai --modelo gpt-4o --prompt investigacion --max-costo 4
python codigo\baselines.py vlm --conjunto ddi --npz features\feats_ddi_dermlip.npz --imagenes "DDI dataset" --proveedor openai --modelo gpt-4o --max-costo 3
```
GPT-4o needs `OPENAI_API_KEY` (never commit it). Full DDI cost about 1.5 USD per run. Responses are cached in `respuestas.jsonl`, and refusals are recorded and reported by skin type.

### 8. Ablation
```
python codigo\ablacion.py --paquete modelos\bsa_dermlip_r.joblib --milk features\feats_milk_dermlip.npz --ddi features\feats_ddi_dermlip.npz --fitz features\feats_fitz_dermlip.npz --midas features\feats_midas_dermlip.npz
```

### 9. Revision analyses: data audit, matched operating points, histopathology-only memory
```
python codigo\auditoria_datos.py --csv splits\milk10k_split_por_lesion.csv --milk features\feats_milk_dermlip.npz --paquete modelos\bsa_dermlip_r.joblib --externo ddi=features\feats_ddi_dermlip.npz fitz=features\feats_fitz_dermlip.npz midas=features\feats_midas_dermlip.npz ddi2=features\feats_ddi2_dermlip.npz pad=features\feats_pad_dermlip.npz
python codigo\puntos_operacion.py --paquete modelos\bsa_dermlip_r.joblib --milk features\feats_milk_dermlip.npz --zeroshot modelos\texto_dermlip.npz --ddi features\feats_ddi_dermlip.npz --fitz features\feats_fitz_dermlip.npz --midas features\feats_midas_dermlip.npz --ddi2 features\feats_ddi2_dermlip.npz --pad features\feats_pad_dermlip.npz --gpt4o directo=salidas\base_ddi_gpt-4o\puntajes.csv investigacion=salidas\base_ddi_gpt-4o_investigacion\puntajes.csv
python codigo\memoria_histopatologia.py --csv splits\milk10k_split_por_lesion.csv --paquete modelos\bsa_dermlip_r.joblib --milk features\feats_milk_dermlip.npz --ddi features\feats_ddi_dermlip.npz --fitz features\feats_fitz_dermlip.npz --midas features\feats_midas_dermlip.npz --ddi2 features\feats_ddi2_dermlip.npz --pad features\feats_pad_dermlip.npz
```
The lesion-level MILK10K split manifest produced by the audit (ISIC identifiers, partition, out-of-fold fold, tone, diagnosis, memory membership) is in `manifiestos/manifiesto_milk10k.csv`.

## Scripts

| Script | Purpose |
|---|---|
| `make_split.py` | Lesion-level split of MILK10K |
| `baseline_fase1.py`, `recalibracion_tono.py`, `fusion_metadatos.py`, `agente_evidencia.py`, `verificador.py`, `desacuerdo_modalidad.py` | First-stage components on MILK10K (DINOv2) |
| `validacion_ddi.py`, `memoria_ddi.py`, `validacion_ddi2.py`, `validacion_pad.py`, `validacion_fitz.py` | First-stage external validation and adaptive memory; `validacion_ddi.py` holds shared pieces (model, case index, thresholds) |
| `extraer_fm.py` | PanDerm/DermLIP features in the same order as the DINOv2 files |
| `bsa_agente.py` | The agent: `preparar` (freeze), `caso` (one image with report), `evaluar`, `reverificar` (claim-level verification) |
| `baselines.py` | DermLIP zero-shot, VLM-alone baselines (Ollama / OpenAI) and comparisons |
| `descargar_midas.py`, `evaluar_midas.py` | Final test on MRA-MIDAS |
| `evaluar_secundarios.py` | Secondary tests on DDI-2 and PAD-UFES-20 |
| `ablacion.py` | Removes one component at a time, re-fitting thresholds on MILK10K |
| `probar_vlm.py` | Smoke test of the local vision–language model |
| `auditoria_datos.py` | Data-leakage audit: partition and fold counts, diagnostic confirmation, near-duplicates, MRA-MIDAS composition, split manifest |
| `puntos_operacion.py` | Systems at their own thresholds and at matched sensitivity / referral rate, refer-all policy, sensitivity–referral curves, GPT-4o refusal policies |
| `memoria_histopatologia.py` | Sensitivity analysis with the case memory restricted to histopathology-confirmed cases |

All scripts must stay in the same folder (`codigo/`), because they import shared pieces from each other. Repeated runs may differ in the third decimal depending on library versions and hardware.

## Citation

If you use this code, please cite the article (reference will be added upon publication).

## Licence

Code: MIT License (see `LICENSE`). The datasets and the pretrained models keep their own licences and are not redistributed here.
