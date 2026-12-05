# Extracción Conjunta de Tripletas de Opinión por Aspectos en Español (SemEval-2016 T5)

Proyecto final de **Procesamiento de Lenguaje Natural** (Propuesta P5) — UPIIT, Instituto Politécnico Nacional.  
**Integrantes:** Francisco Domínguez Salas y Nelly Sarai Vázquez Hernández.

## Descripción General
Implementación y evaluación comparativa de tres paradigmas para la extracción conjunta de tripletas `(target, category, polarity)` en reseñas de restaurantes en español (`SemEval-2016 Task 5 Subtask 1`):
1. **Baseline simbólico (`src/models/baseline_rules.py`):** Extracción léxico-sintáctica basada en dependencias con `spaCy` (`es_core_news_md`) y lexicones de polaridad.
2. **Etiquetado secuencial conjunto (`src/models/train_bio.py`):** Arquitectura discriminativa de doble cabezal (`BIO + Categoría`) sobre `BETO` y `RoBERTuito`.
3. **Generación estructurada JSON (`src/models/train_generative.py`):** Inferencia *few-shot* y ajuste fino paramétrico ligero (`QLoRA`) sobre `Qwen/Qwen2.5-3B-Instruct`.

## Estructura del Repositorio
- `configs/experiment_config.json`: Hiperparámetros congelados, particiones y semillas (`42`, `123`, `2026`).
- `data/processed/`: Particiones fijas estratificadas (`train_split.json`: 1,517 oraciones; `val_split.json`: 380 oraciones; `test_gold.json`: 850 oraciones) y catálogos cerrados (`catalogos.json`).
- `src/data/prepare_splits.py`: Parseo de XML oficial, deduplicación y validación de cero fuga de datos.
- `src/models/`: Pipelines de reglas, etiquetado secuencial `BIO+Cat` y generación JSON con `QLoRA`.
- `src/evaluation/metrics.py`: Evaluador oficial de $P$, $R$, $F_1$ exacto de tripletas, desglose explícito/implícito (`NULL`) y Tasa de Alucinación ($H_{\text{rate}}$).
- `results/`: Tablas consolidadas en prueba (`resultados_test_final.json`, `tabla_final_test.csv`), prueba estadística (`bootstrap_test.json`) y casos para análisis de errores (`errores_test_analisis.csv`).
- `run_all.py`: Script maestro para reproducir las tablas finales y los resultados de significancia estadística.

## Instalación y Reproducción (Entrega Final v1.0)
```bash
pip install -r requirements.txt
python -m spacy download es_core_news_md
python run_all.py

