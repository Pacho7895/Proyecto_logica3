# Proyecto Vecino Cercano (Python)

## Estructura
- data/: contiene unit5_dataset.json y unit6_full_dataset.json
- src/: scripts de Python para generar y ejecutar análisis KNN
- requirements.txt: dependencias de Python

## Guía de inicio rápido
1. Cree un entorno virtual e instale los requisitos:
```bash
python -m venv venv
source venv/bin/activate # o `venv\\Scripts\\activate` en Windows
pip install -r src/requirements.txt
```
2. Genere el conjunto de datos unit6 (si desea agregar campos de socialSimilarity):
```bash
python src/generate_unit6_dataset.py
```
3. Ejecute algoritmos, por ejemplo:
```bash
python src/knn_algorithm_1_basic_similarity.py
```

## Notas
- Si desea usar la URL del generador JSON remoto, descárguela en data/unit5_dataset.json y vuelva a ejecutar `generate_unit6_dataset.py`.