@echo off
REM ============================================================
REM  Reproduce TODOS los resultados de la fase 1 a partir de las
REM  caracteristicas ya extraidas (carpeta features). No necesita
REM  las imagenes ni GPU. Tarda unos minutos.
REM  Uso: reproducir_resultados.bat
REM ============================================================
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set F=features
set R=resultados
set SPLIT=splits\milk10k_split_por_lesion.csv
if not exist "%R%" mkdir "%R%"

for %%A in (feats_dinov2 feats_ddi_dinov2 feats_ddi2_dinov2 feats_pad_dinov2 feats_fitz_dinov2) do (
  if not exist "%F%\%%A.npz" (
    echo Falta %F%\%%A.npz. Corre organizar.py o extraer_features.bat primero.
    exit /b 1
  )
)

echo.
echo [1/11] Baseline MILK10k (DINOv2 + regresion logistica)
python codigo\baseline_fase1.py train --feats "%F%\feats_dinov2.npz" --out "%R%\01_baseline" || goto error

echo [2/11] Umbrales por tono
python codigo\recalibracion_tono.py --feats "%F%\feats_dinov2.npz" --C 0.01 --out "%R%\02_recalibracion" || goto error

echo [3/11] Fusion con metadatos
python codigo\fusion_metadatos.py --feats "%F%\feats_dinov2.npz" --split-csv "%SPLIT%" --out "%R%\03_fusion" || goto error

echo [4/11] Agente de Evidencia
python codigo\agente_evidencia.py evaluar --feats "%F%\feats_dinov2.npz" --split-csv "%SPLIT%" --out "%R%\04_evidencia" || goto error

echo [5/11] Verificador
python codigo\verificador.py --feats "%F%\feats_dinov2.npz" --out "%R%\05_verificador" || goto error

echo [6/11] Desacuerdo clinica / dermatoscopia
python codigo\desacuerdo_modalidad.py --feats "%F%\feats_dinov2.npz" --out "%R%\06_modalidad" || goto error

echo [7/11] Validacion externa DDI
python codigo\validacion_ddi.py evaluar --milk "%F%\feats_dinov2.npz" --ddi "%F%\feats_ddi_dinov2.npz" --out "%R%\07_ddi" || goto error

echo [8/11] Memoria con casos DDI
python codigo\memoria_ddi.py --milk "%F%\feats_dinov2.npz" --ddi "%F%\feats_ddi_dinov2.npz" --C 0.03 --out "%R%\08_memoria_ddi" || goto error

echo [9/11] Validacion externa DDI-2
python codigo\validacion_ddi2.py evaluar --milk "%F%\feats_dinov2.npz" --ddi2 "%F%\feats_ddi2_dinov2.npz" --ddi "%F%\feats_ddi_dinov2.npz" --out "%R%\09_ddi2" || goto error

echo [10/11] Validacion externa PAD-UFES-20
python codigo\validacion_pad.py evaluar --milk "%F%\feats_dinov2.npz" --pad "%F%\feats_pad_dinov2.npz" --ddi "%F%\feats_ddi_dinov2.npz" --out "%R%\10_pad" || goto error

echo [11/11] Validacion externa Fitzpatrick17k
python codigo\validacion_fitz.py evaluar --milk "%F%\feats_dinov2.npz" --fitz "%F%\feats_fitz_dinov2.npz" --ddi "%F%\feats_ddi_dinov2.npz" --out "%R%\11_fitz" || goto error

echo.
echo Listo. Resultados en la carpeta %R%
exit /b 0

:error
echo.
echo *** Se detuvo por un error en el paso anterior. ***
exit /b 1
