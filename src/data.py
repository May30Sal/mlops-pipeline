import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple


def load_data(filepath: str) -> np.ndarray:
    """
    Carrega pontos lat/lng de um arquivo CSV.

    O CSV deve ter colunas 'lat' e 'lng'.
    Retorna um array numpy de shape (n, 2).

    Parâmetros:
        filepath: caminho para o arquivo CSV

    Retorna:
        np.ndarray de shape (n, 2)
    """
    # Ler o CSV
    df = pd.read_csv(filepath)
    
    # Pegar as coordenadas e converter para um array
    points = df[['lat', 'lng']].values
    
    return points


def prepare_features(points: np.ndarray) -> Tuple[np.ndarray, StandardScaler]:
    """
    Normaliza os features usando StandardScaler.

    Parâmetros:
        points: array numpy de shape (n, 2) com lat/lng

    Retorna:
        Tupla (features_normalizados, scaler)
        O scaler deve ser guardado para inverter a transformação depois.
    """
    # Iniciar o scaler
    scaler = StandardScaler()
    
    # Ajustar o scaler aos dados e normalizar as coordenadas
    features = scaler.fit_transform(points)
    
    # Retornar a tupla com os features normalizados e o scaler treinado
    return features, scaler
