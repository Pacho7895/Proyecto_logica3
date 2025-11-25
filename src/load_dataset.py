import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / 'data'

def load(path='unit6_full_dataset.json'):
    """Carga el dataset desde el archivo JSON"""
    try:
        p = DATA_DIR / path
        with p.open('r', encoding='utf-8') as f:
            data = json.load(f)
        print(f' Dataset cargado: {len(data)} registros')
        return data
    except FileNotFoundError:
        print(f' Error: Archivo {path} no encontrado en {DATA_DIR}')
        return []
    except json.JSONDecodeError:
        print(' Error: Archivo JSON corrupto')
        return []

if __name__ == '__main__':
    data = load()
    if data:
        print('Ejemplo del primer usuario:')
        print(json.dumps(data[0], indent=2))