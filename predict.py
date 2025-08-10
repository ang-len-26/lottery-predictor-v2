import numpy as np
import pandas as pd

from data_loader import load_data, build_features_and_labels
from model import load_trained_model
from utils import get_max_number_for_date

# ✅ Puedes ajustar esta constante si quieres usar más o menos sorteos
LOOKBACK = 5

def predict_next_numbers():
    print("📦 Cargando datos...")
    df = load_data()
    
    print("🔍 Tomando el último sorteo para la predicción...")
    last_draw_date = df["fecha"].max()
    df = df.sort_values("fecha")

    print(f"📉 Usando los últimos {LOOKBACK} sorteos para la predicción...")
    X, _ = build_features_and_labels(df, lookback=LOOKBACK)
    
    if len(X) == 0:
        print(f"❌ No hay suficientes sorteos para generar una predicción. Se requieren al menos {LOOKBACK}.")
        return

    X_last = X[-1:]

    print("📁 Cargando modelo entrenado...")
    model = load_trained_model()

    print("🔮 Generando predicción...")
    predictions = model.predict(X_last)
    predicted_numbers = []
    max_number = get_max_number_for_date(last_draw_date)

    for i, output in enumerate(predictions):
        pred_probs = output[0].copy()  # Copiar para no modificar original
        attempts = 0
        
        while attempts < max_number:
            pred_idx = np.argmax(pred_probs)
            candidate = pred_idx + 1
            
            if candidate <= max_number and candidate not in predicted_numbers:
                predicted_numbers.append(candidate)
                break
            else:
                pred_probs[pred_idx] = 0  # ✅ Corregido
                attempts += 1
        
        if len(predicted_numbers) == i:  # No se encontró número válido
            # Seleccionar cualquier número válido no usado
            available = [n for n in range(1, max_number + 1) if n not in predicted_numbers]
            if available:
                predicted_numbers.append(np.random.choice(available))

    numeros_limpios = sorted(predicted_numbers)
    
    print("\n🎯 Números predichos para el próximo sorteo:")
    print("🎰", " - ".join(f"{n:02d}" for n in numeros_limpios))

if __name__ == "__main__":
    predict_next_numbers()
