import numpy as np
from sklearn.cluster import KMeans


def train_model(features: np.ndarray, n_clusters: int = 5, random_state: int = 42) -> KMeans:
    """
    Treina um modelo KMeans com os features fornecidos.

    Parâmetros:
        features: array numpy normalizado de shape (n, 2)
        n_clusters: número de clusters desejado
        random_state: semente para reprodutibilidade

    Retorna:
        Modelo KMeans treinado
    """
    # Instanciar o modelo com os parâmetros da função
    model = KMeans(n_clusters=n_clusters, random_state=random_state)
    
    # Treinar o modelo com os dados normalizados
    model.fit(features)
    
    # Retornar o modelo já treinado
    return model
