import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from load_dataset import load

def build_X_cluster(data):
    """Construye matriz con múltiples características para clustering"""
    if not data:
        return np.array([])
    
    engagement_data = []
    freq_data = []
    growth_data = []
    
    for rec in data:
        social_sim = rec.get('socialSimilarity', {})
        
        engagement = social_sim.get('dailyEngagement', [])
        frequency = social_sim.get('postingFrequency', 0)
        growth = social_sim.get('followerGrowthRate', 0)
        
        if engagement:  # Solo incluir usuarios con datos completos
            engagement_data.append(engagement)
            freq_data.append([frequency])
            growth_data.append([growth])
    
    if not engagement_data:
        return np.array([])
    
    # Escalar todas las características
    scaler = StandardScaler()
    
    engagement_scaled = scaler.fit_transform(engagement_data)
    freq_scaled = scaler.fit_transform(freq_data)
    growth_scaled = scaler.fit_transform(growth_data)
    
    # Combinar todas las características
    X = np.hstack([engagement_scaled, freq_scaled, growth_scaled])
    return X

def build_neighbor_clusters(data, k=5):
    """Construye clusters basados en vecinos más cercanos"""
    X = build_X_cluster(data)
    
    if X.size == 0:
        return []
    
    print(f" Construyendo clusters para {len(X)} usuarios")
    print(f" Características por usuario: {X.shape[1]}")
    
    knn = NearestNeighbors(n_neighbors=min(k+1, len(X)))
    knn.fit(X)
    
    clusters = []
    for i in range(len(data)):
        if i < len(X):  # Asegurar que tenemos datos para este usuario
            _, inds = knn.kneighbors([X[i]])
            # Excluir el propio usuario del cluster
            cluster_members = [idx for idx in inds[0] if idx != i]
            clusters.append({
                'center_user': i,
                'members': cluster_members[:k],
                'cluster_size': len(cluster_members[:k])
            })
    
    return clusters

def print_cluster_results(data, clusters):
    """Muestra resultados del clustering"""
    print(f"\n👥 RESULTADOS DE CLUSTERING")
    print("=" * 40)
    
    for i, cluster in enumerate(clusters[:3]):  # Mostrar solo 3 clusters
        center_user = data[cluster['center_user']]
        print(f"\nCluster {i+1} - Usuario central: {center_user['username']}")
        print(f"Miembros del cluster ({cluster['cluster_size']} usuarios):")
        
        for j, member_idx in enumerate(cluster['members'][:3]):  # Mostrar primeros 3
            member = data[member_idx]
            content = member['socialSimilarity']['contentPreference']
            growth = member['socialSimilarity']['followerGrowthRate']
            print(f"  {j+1}. {member['username']} (Contenido: {content}, Crecimiento: {growth:.3f})")
        
        if cluster['cluster_size'] > 3:
            print(f"  ... y {cluster['cluster_size'] - 3} más")

if __name__ == '__main__':
    data = load()
    if data and len(data) > 1:
        clusters = build_neighbor_clusters(data, k=4)
        if clusters:
            print_cluster_results(data, clusters)
        else:
            print(" No se pudieron generar clusters")
    else:
        print(" No hay suficientes datos para clustering")
