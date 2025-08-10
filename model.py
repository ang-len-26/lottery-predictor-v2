import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os

MODEL_PATH = "models/lottery_model.h5"

def build_model(input_dim: int) -> tf.keras.Model:
    inputs = Input(shape=(input_dim,))
    
    # Red más profunda con regularización
    x = Dense(256, activation='relu')(inputs)
    x = Dropout(0.4)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    
    # Capa compartida para capturar patrones comunes
    shared = Dense(32, activation='relu')(x)
    
    # Salidas independientes pero con información compartida
    outputs = []
    for i in range(6):
        branch = Dense(32, activation='relu')(shared)
        out = Dense(50, activation='softmax', name=f"output_{i}")(branch)
        outputs.append(out)
    
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=["categorical_crossentropy"] * 6,
        metrics=["accuracy"] * 6
    )
    return model

def train_model(X, y, model_path: str = MODEL_PATH) -> tf.keras.Model:
    model = build_model(X.shape[1])
    
    y_outputs = [y[:, i, :] for i in range(6)]
    
    # Callbacks mejorados
    callbacks = [
        EarlyStopping(monitor='loss', patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(model_path, save_best_only=True, monitor='loss')
    ]
    
    # Entrenamiento con validación
    history = model.fit(
        X, y_outputs,
        epochs=200,
        batch_size=16,  # Batch más pequeño para mejor convergencia
        validation_split=0.2,
        verbose=1,
        callbacks=callbacks
    )
    
    print(f"✅ Modelo entrenado y guardado en: {model_path}")
    return model

def load_trained_model(model_path: str = MODEL_PATH) -> tf.keras.Model:
    return tf.keras.models.load_model(model_path)