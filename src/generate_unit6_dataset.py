import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / 'data'
unit5_path = DATA_DIR / 'unit5_dataset.json'
out_path = DATA_DIR / 'unit6_full_dataset.json'

def generate_unit6_fields():
    """Genera campos de Unit 6 con datos más realistas y variados"""
    content_types = ["text", "image", "video", "mixed"]
    engagement_levels = ["low", "medium", "high"]
    
    # Generar engagement diario más realista
    base_engagement = random.randint(5, 30)
    daily_engagement = [
        max(1, base_engagement + random.randint(-5, 10)) 
        for _ in range(7)
    ]
    
    return {
        "socialSimilarity": {
            "dailyEngagement": daily_engagement,
            "contentPreference": random.choice(content_types),
            "postingFrequency": random.randint(1, 10),
            "followerGrowthRate": round(random.uniform(-0.05, 0.25), 3),
            "engagementLevel": random.choice(engagement_levels),
            "userSimilarityScore": round(random.uniform(0.3, 0.95), 2)
        }
    }

def main():
    """Función principal para generar el dataset de Unit 6"""
    try:
        if not unit5_path.exists():
            print(f" Archivo {unit5_path} no encontrado")
            return
        
        with unit5_path.open('r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f" Cargados {len(data)} registros de Unit 5")
        
        updated = []
        for i, rec in enumerate(data):
            updated_rec = dict(rec)  # Copia del registro original
            
            if 'socialSimilarity' not in updated_rec:
                updated_rec.update(generate_unit6_fields())
                print(f" Añadidos campos Unit 6 al usuario {i}")
            
            updated.append(updated_rec)
        
        # Guardar archivo actualizado
        with out_path.open('w', encoding='utf-8') as f:
            json.dump(updated, f, indent=2, ensure_ascii=False)
        
        print(f" Dataset guardado: {out_path}")
        print(f" Total de usuarios procesados: {len(updated)}")
        
    except Exception as e:
        print(f" Error: {e}")

if __name__ == '__main__':
    main()
