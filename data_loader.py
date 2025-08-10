import pandas as pd
import numpy as np
from utils import get_max_number_for_date

def load_data(path: str = "data/historial_loteria.xlsx") -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = ["fecha", "N1", "N2", "N3", "N4", "N5", "N6"]  # Renombrar en minúscula
    df = df.dropna().reset_index(drop=True)
    df["fecha"] = pd.to_datetime(df["fecha"])  # Asegurar formato datetime
    return df

def build_features_and_labels(df: pd.DataFrame, lookback: int = 5):
    X, y = [], []

    for i in range(lookback, len(df)):
        target_date = df.iloc[i]["fecha"]
        max_number = get_max_number_for_date(target_date)
        
        recent = df.iloc[i - lookback:i]
        
        # Vector de frecuencias con pesos exponenciales
        freq_vector = np.zeros(50, dtype=np.float32)
        
        # Nuevas características estadísticas
        stats_vector = np.zeros(10, dtype=np.float32)  # Vector para estadísticas
        
        all_numbers = []
        for idx, (_, row) in enumerate(recent.iterrows()):
            peso = np.exp(idx * 0.5)  # Peso exponencial en lugar de lineal
            numbers_in_draw = [int(n) for n in row[1:] if 1 <= n <= max_number]
            all_numbers.extend(numbers_in_draw)
            
            for n in numbers_in_draw:
                freq_vector[n - 1] += peso
        
        # Estadísticas adicionales
        if all_numbers:
            stats_vector[0] = np.mean(all_numbers) / max_number  # Media normalizada
            stats_vector[1] = np.std(all_numbers) / max_number   # Desviación estándar normalizada
            stats_vector[2] = (max(all_numbers) - min(all_numbers)) / max_number  # Rango
            stats_vector[3] = len(set(all_numbers)) / len(all_numbers)  # Diversidad
            # Distribución por rangos
            stats_vector[4] = sum(1 for n in all_numbers if n <= max_number//3) / len(all_numbers)  # Números bajos
            stats_vector[5] = sum(1 for n in all_numbers if max_number//3 < n <= 2*max_number//3) / len(all_numbers)  # Números medios
            stats_vector[6] = sum(1 for n in all_numbers if n > 2*max_number//3) / len(all_numbers)  # Números altos
            # Patrones de paridad
            stats_vector[7] = sum(1 for n in all_numbers if n % 2 == 0) / len(all_numbers)  # Pares
            stats_vector[8] = sum(1 for n in all_numbers if n % 2 == 1) / len(all_numbers)  # Impares
        
        # Combinar características
        combined_features = np.concatenate([freq_vector, stats_vector])
        
        # Etiquetas (sin cambios)
        current_draw = df.iloc[i][1:]
        winning_numbers = [int(n) for n in current_draw if 1 <= n <= max_number]

        if len(winning_numbers) == 6:
            X.append(combined_features)
            y_sample = np.zeros((6, 50), dtype=np.float32)
            for j, n in enumerate(winning_numbers):
                y_sample[j][n - 1] = 1.0
            y.append(y_sample)

    return np.array(X), np.array(y)
