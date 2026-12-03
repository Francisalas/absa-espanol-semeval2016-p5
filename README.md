# Extracción Conjunta de Tripletas de Opinión por Aspectos en Español (SemEval-2016 T5)

Proyecto final de **Procesamiento de Lenguaje Natural** (Propuesta P5) — UPIIT, Instituto Politécnico Nacional.  
**Integrantes:** Francisco Domínguez Salas y Nelly Sarai Vázquez Hernández.

## Estructura del Repositorio
- `data/processed/`: Particiones fijas estratificadas (`train_split.json`, `val_split.json`, `test_gold.json`) y catálogos cerrados (`catalogos.json`) con `seed=42`.
- `src/data/prepare_splits.py`: Parseo de XML SemEval-2016, deduplicación y validación de cero fuga de datos.
- `src/models/baseline_rules.py`: Baseline simbólico basado en dependencias sintácticas (`spaCy`) y lexicones en español.
- `src/evaluation/metrics.py`: Evaluador oficial de $P$, $R$, $F_1$ exacto de tripletas, desglose explícito/implícito (`NULL`) y Tasa de Alucinación ($H_{\text{rate}}$).
- `results/`: Métricas y predicciones guardadas por modelo.

## Reproducción (Avance H3)
```bash
pip install -r requirements.txt
python -m spacy download es_core_news_md
python src/data/prepare_splits.py
PYTHONPATH=. python src/models/baseline_rules.py

!git add README.md requirements.txt
!git commit -m "docs(repo): documentar estructura, reproducción y resultados del baseline para H3"
!git push origin main
