import pandas as pd
from data_loader import load_data, build_features_and_labels
from model import train_model

# ✅ Puedes ajustar fácilmente esta constante
LOOKBACK = 5

def main():
    print("📊 Cargando datos...")
    df = load_data()
    print(f"✔️ Total sorteos cargados: {len(df)}")

    print("🧠 Construyendo vectores de entrada y etiquetas...")
    X, y = build_features_and_labels(df, lookback=LOOKBACK)

    if len(X) == 0:
        print(f"❌ No hay suficientes datos para entrenar. Se requieren al menos {LOOKBACK + 1} sorteos.")
        return

    print(f"✔️ Muestras de entrenamiento: {X.shape[0]}")

    print("🔧 Entrenando modelo...")
    train_model(X, y)

if __name__ == "__main__":
    main()
