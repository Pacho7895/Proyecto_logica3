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

def find_neighbors_basic(data, k=5, user_index=0):
    """Encuentra vecinos más cercanos basado en engagement diario"""
    X = build_X_basic(data)
    
    if X.size == 0:
        print(" No hay datos de engagement para procesar")
        return [], []
    
    print(f" Procesando {len(X)} usuarios con {X.shape[1]} días de engagement")
    
    # Usar distancia euclidiana
    knn = NearestNeighbors(n_neighbors=min(k+1, len(X)), metric='euclidean')
    knn.fit(X)
    
    distances, indices = knn.kneighbors([X[user_index]])
    
    # Excluir el propio usuario (índice 0)
    result_indices = [idx for idx in indices[0] if idx != user_index][:k]
    result_distances = [distances[0][i] for i in range(len(indices[0])) 
                       if indices[0][i] != user_index][:k]
    
    return result_distances, result_indices

def print_results(data, distances, indices, user_index):
    """Muestra resultados de forma legible"""
    print(f"\n VECINOS MÁS CERCANOS para Usuario {user_index} ({data[user_index]['username']})")
    print("=" * 50)
    
    target_engagement = data[user_index]['socialSimilarity']['dailyEngagement']
    print(f"Engagement objetivo: {target_engagement}")
    print("\nUsuarios similares:")
    
    for i, (idx, dist) in enumerate(zip(indices, distances)):
        user = data[idx]
        engagement = user['socialSimilarity']['dailyEngagement']
        print(f"{i+1}. {user['username']} (Distancia: {dist:.2f})")
        print(f"   Engagement: {engagement}")

if __name__ == '__main__':
    data = load()
    if data and len(data) > 1:
        distances, indices = find_neighbors_basic(data, k=3, user_index=0)
        print_results(data, distances, indices, 0)
    else:
        print(" No hay suficientes datos para realizar el análisis")