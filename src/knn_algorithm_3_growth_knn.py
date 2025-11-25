import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from load_dataset import load

def build_X_growth(data):
    """Construye matriz con tasa de crecimiento y nivel de engagement"""
    if not data:
        return np.array([])
    
    growth_data = []
    engagement_levels = []
    
    engagement_map = {'low': 0, 'medium': 1, 'high': 2}
    
    for rec in data:
        social_sim = rec.get('socialSimilarity', {})
        growth = social_sim.get('followerGrowthRate', 0)
        engagement = social_sim.get('engagementLevel', 'medium')
        
        growth_data.append([growth])
        engagement_levels.append([engagement_map.get(engagement, 1)])
    
    # Escalar ambos features
    scaler = StandardScaler()
    growth_scaled = scaler.fit_transform(growth_data)
    engagement_scaled = scaler.fit_transform(engagement_levels)
    
    # Combinar características
    X = np.hstack([growth_scaled, engagement_scaled])
    return X

def find_neighbors_growth(data, k=5, user_index=0):
    """Encuentra vecinos con crecimiento similar"""
    X = build_X_growth(data)
    
    if X.size == 0:
        return [], []
    
    knn = NearestNeighbors(n_neighbors=min(k+1, len(X)), metric='euclidean')
    knn.fit(X)
    
    distances, indices = knn.kneighbors([X[user_index]])
    
    result_indices = [idx for idx in indices[0] if idx != user_index][:k]
    result_distances = [distances[0][i] for i in range(len(indices[0])) 
                       if indices[0][i] != user_index][:k]
    
    return result_distances, result_indices

def print_growth_results(data, distances, indices, user_index):
    """Muestra resultados de crecimiento similar"""
    print(f"\n VECINOS POR CRECIMIENTO para Usuario {user_index}")
    print("=" * 50)
    
    target_user = data[user_index]
    target_growth = target_user['socialSimilarity']['followerGrowthRate']
    target_engagement = target_user['socialSimilarity']['engagementLevel']
    
    print(f"Crecimiento objetivo: {target_growth:.3f}, Engagement: {target_engagement}")
    print("\nUsuarios con crecimiento similar:")
    
    for i, (idx, dist) in enumerate(zip(indices, distances)):
        user = data[idx]
        growth = user['socialSimilarity']['followerGrowthRate']
        engagement = user['socialSimilarity']['engagementLevel']
        print(f"{i+1}. {user['username']} (Similitud: {1/(1+dist):.3f})")
        print(f"   Crecimiento: {growth:.3f}, Engagement: {engagement}")

if __name__ == '__main__':
    data = load()
    if data and len(data) > 1:
        distances, indices = find_neighbors_growth(data, k=3, user_index=0)
        print_growth_results(data, distances, indices, 0)