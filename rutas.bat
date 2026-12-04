@echo off
REM ============================================================
REM  Rutas a los datos. Edita SOLO este archivo.
REM  Las rutas pueden llevar espacios; no pongas comillas aqui.
REM ============================================================

REM --- MILK10k ---
set MILK_GT=C:\proyecto_agentes\datos\MILK10k\MILK10k_Training_GroundTruth.csv
set MILK_META=C:\proyecto_agentes\datos\MILK10k\MILK10k_Training_Metadata.csv
set MILK_SUPP=C:\proyecto_agentes\datos\MILK10k\MILK10k_Training_Supplement.csv
set MILK_IMGS=C:\proyecto_agentes\datos\MILK10k\MILK10k_Training_Input

REM --- DDI (usa la carpeta interior "DDI dataset\DDI dataset") ---
set DDI_CSV=C:\proyecto_agentes\datos\DDI dataset\DDI dataset\ddi_metadata.csv
set DDI_IMGS=C:\proyecto_agentes\datos\DDI dataset\DDI dataset

REM --- DDI-2 (el xlsx esta en la carpeta exterior) ---
set DDI2_XLSX=C:\proyecto_agentes\datos\DDI-2\NOMBRE_DEL_ARCHIVO.xlsx
set DDI2_IMGS=C:\proyecto_agentes\datos\DDI-2\DDI-2

REM --- PAD-UFES-20 ---
set PAD_CSV=C:\proyecto_agentes\datos\PAD-UFES-20\metadata.csv
set PAD_IMGS=C:\proyecto_agentes\datos\PAD-UFES-20\images

REM --- Fitzpatrick17k (solo la carpeta original, no tus subcarpetas) ---
set FITZ_CSV=C:\proyecto_agentes\datos\Fitzpatrick17k\fitzpatrick17k.csv
set FITZ_IMGS=C:\proyecto_agentes\datos\Fitzpatrick17k\Fitzpatrick17k dataset
