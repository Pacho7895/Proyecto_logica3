import numpy as np
from sklearn.neighbors import NearestNeighbors
from load_dataset import load

def build_X_basic(data):
    """Construye matriz de características para engagement diario"""
    if not data:
        return np.array([])
    
    engagement_data = []
    for rec in data:
        engagement = rec.get('socialSimilarity', {}).get('dailyEngagement', [])
        if engagement:
            engagement_data.append(engagement)
    
    return np.array(engagement_data)

def knn_analysis(data, metrics=['euclidean', 'manhattan', 'cosine'], Ks=[2, 3, 5]):
    """Analiza diferentes métricas y valores de K"""
    X = build_X_basic(data)
    
    if X.size == 0:
        return {}
    
    results = {}
    print(" ANÁLISIS DE PARÁMETROS KNN")
    print("=" * 40)
    
    for m in metrics:
        results[m] = {}
        print(f"\n Métrica: {m.upper()}")
        
        for k in Ks:
            if k >= len(X):
                print(f"  K={k}:  K demasiado grande para el dataset")
                continue
                
            knn = NearestNeighbors(n_neighbors=min(k+1, len(X)), metric=m)
            knn.fit(X)
            dist, ind = knn.kneighbors([X[0]])
            
            # Excluir el propio usuario
            neighbors = [idx for idx in ind[0] if idx != 0][:k]
            avg_distance = np.mean([dist[0][i] for i in range(len(ind[0])) 
                                  if ind[0][i] != 0][:k])
            
            results[m][k] = {
                'neighbors': neighbors,
                'avg_distance': avg_distance,
                'num_neighbors': len(neighbors)
            }
            
            print(f"  K={k}: {len(neighbors)} vecinos, Distancia promedio: {avg_distance:.3f}")
    
    return results

if __name__ == '__main__':
    data = load()
    if data and len(data) > 1:
        res = knn_analysis(data)
        print(f"\n Análisis completado con {len(data)} usuarios")
    else:
        print(" No hay suficientes datos para el análisis")