import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from load_dataset import load

def build_X_content(data):
    """Construye matriz combinando contenido preferido y frecuencia"""
    if not data:
        return np.array([])
    
    content_data = []
    freq_data = []
    
    for rec in data:
        social_sim = rec.get('socialSimilarity', {})
        content = social_sim.get('contentPreference', 'unknown')
        frequency = social_sim.get('postingFrequency', 0)
        
        content_data.append([content])
        freq_data.append([frequency])
    
    # Codificar contenido categórico
    encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')
    content_encoded = encoder.fit_transform(content_data)
    
    # Escalar frecuencia
    scaler = StandardScaler()
    freq_scaled = scaler.fit_transform(freq_data)
    
    # Combinar características
    X = np.hstack([content_encoded, freq_scaled])
    return X

def find_neighbors_content(data, k=5, user_index=0):
    """Encuentra vecinos basado en tipo de contenido y frecuencia"""
    X = build_X_content(data)
    
    if X.size == 0:
        return [], []
    
    knn = NearestNeighbors(n_neighbors=min(k+1, len(X)), metric='euclidean')
    knn.fit(X)
    
    distances, indices = knn.kneighbors([X[user_index]])
    
    # Excluir el propio usuario
    result_indices = [idx for idx in indices[0] if idx != user_index][:k]
    result_distances = [distances[0][i] for i in range(len(indices[0])) 
                       if indices[0][i] != user_index][:k]
    
    return result_distances, result_indices

def print_content_results(data, distances, indices, user_index):
    """Muestra resultados de matching de contenido"""
    print(f"\n VECINOS POR CONTENIDO para Usuario {user_index}")
    print("=" * 50)
    
    target_user = data[user_index]
    target_content = target_user['socialSimilarity']['contentPreference']
    target_freq = target_user['socialSimilarity']['postingFrequency']
    
    print(f"Contenido objetivo: {target_content}, Frecuencia: {target_freq}/semana")
    print("\nUsuarios con contenido similar:")
    
    for i, (idx, dist) in enumerate(zip(indices, distances)):
        user = data[idx]
        content = user['socialSimilarity']['contentPreference']
        freq = user['socialSimilarity']['postingFrequency']
        print(f"{i+1}. {user['username']} (Similitud: {1/(1+dist):.3f})")
        print(f"   Contenido: {content}, Frecuencia: {freq}/semana")

if __name__ == '__main__':
    data = load()
    if data and len(data) > 1:
        distances, indices = find_neighbors_content(data, k=3, user_index=0)
        print_content_results(data, distances, indices, 0)