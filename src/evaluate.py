import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def evaluate_model(model: KMeans, features: np.ndarray) -> dict:
    """
    Avalia o modelo treinado e retorna um dicionário com as métricas.

    Parâmetros:
        model: modelo KMeans treinado
        features: array numpy normalizado usado no treino

    Retorna:
        Dicionário com as chaves:
        - 'inertia': float — soma das distâncias quadráticas ao centróide mais próximo
        - 'silhouette_score': float — qualidade dos clusters (entre -1 e 1, maior é melhor)
        - 'n_clusters': int — número de clusters do modelo
    """
    # Extrair a inércia direto do modelo
    inertia = model.inertia_
    
    # Calcular o Silhouette Score usando os dados e as labels que o modelo gerou
    sil = silhouette_score(features, model.labels_)
    
    # Descobrir o número de clusters configurado no modelo
    n_clusters = model.n_clusters
    
    # Montar e retornar o dicionário com os valores arredondados
    metrics = {
        "inertia": round(float(inertia), 4),
        "silhouette_score": round(float(sil), 4),
        "n_clusters": int(n_clusters)
    }
    
    return metrics
