@echo off
REM ============================================================
REM  Recrea la particion de MILK10k y extrae las caracteristicas
REM  DINOv2 de los cinco conjuntos. Necesita las imagenes (edita
REM  rutas.bat) y conviene tener GPU. Puede tardar horas.
REM  Uso: extraer_features.bat
REM ============================================================
setlocal
cd /d "%~dp0"
call rutas.bat
set PYTHONIOENCODING=utf-8
if not exist features mkdir features

echo [1/6] Particion de MILK10k por lesion (semilla 42)
python codigo\make_split.py --gt "%MILK_GT%" --meta "%MILK_META%" --supp "%MILK_SUPP%" --out splits || goto error

echo [2/6] MILK10k
python codigo\baseline_fase1.py extract --split-csv splits\milk10k_split_por_lesion.csv --images "%MILK_IMGS%" --out features\feats_dinov2.npz || goto error

echo [3/6] DDI
python codigo\validacion_ddi.py extract --csv "%DDI_CSV%" --images "%DDI_IMGS%" --out features\feats_ddi_dinov2.npz || goto error

echo [4/6] DDI-2
python codigo\validacion_ddi2.py extract --xlsx "%DDI2_XLSX%" --images "%DDI2_IMGS%" --omitir-faltantes --out features\feats_ddi2_dinov2.npz || goto error

echo [5/6] PAD-UFES-20
python codigo\validacion_pad.py extract --csv "%PAD_CSV%" --images "%PAD_IMGS%" --omitir-faltantes --out features\feats_pad_dinov2.npz || goto error

echo [6/6] Fitzpatrick17k
python codigo\validacion_fitz.py extract --csv "%FITZ_CSV%" --images "%FITZ_IMGS%" --omitir-faltantes --out features\feats_fitz_dinov2.npz || goto error

echo.
echo Listo. Ahora corre reproducir_resultados.bat
exit /b 0

:error
echo.
echo *** Se detuvo por un error en el paso anterior. Revisa rutas.bat ***
exit /b 1
