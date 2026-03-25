import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

# ==========================
# 1. CARGAR CSV
# ==========================

df = pd.read_csv("estres_estudiantes100.csv")

# ==========================
# 2. LIMPIAR COLUMNAS
# ==========================

df.columns = df.columns.str.strip().str.replace("\n", "").str.replace('"', '')

# ==========================
# 3. ELIMINAR COLUMNAS INUTILES
# ==========================

df = df.drop(columns=[
    "ID",
    "Hora de inicio",
    "Hora de finalización",
    "Correo electrónico",
    "Nombre",
    "Hora de la última modificación"
], errors='ignore')

df = df.dropna()

# ==========================
# 4. MAPEO
# ==========================

df["Nivel de estudio"] = df["Nivel de estudio"].map({
    "Ingenieria": 0,
    "Licenciatura": 1
})

semestre_map = {
    "1º-2º": 1,
    "3º-4º": 2,
    "5º-6º": 3,
    "7º-8º": 4,
    "9º-10º": 5
}

df["Semestre"] = df["¿En qué semestre te encuentras actualmente?"].map(semestre_map)

# ==========================
# 5. TARGET
# ==========================

target_col = df.columns[-1]

# 🔥 AQUI ESTA EL CAMBIO CLAVE
# Creamos "estres futuro simulado"

df["estres_futuro"] = df[target_col] + (df["Semestre"] * 0.1)

# limitar entre 1 y 5
df["estres_futuro"] = df["estres_futuro"].clip(1, 5)

# ==========================
# 6. FEATURES
# ==========================

X = df.drop(columns=[target_col, "estres_futuro", "¿En qué semestre te encuentras actualmente?"])
y = df["estres_futuro"]

# ==========================
# 7. ESCALAR
# ==========================

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# ==========================
# 8. SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ==========================
# 9. MODELO
# ==========================

model = Sequential([
    Dense(32, activation='relu', input_shape=(X.shape[1],)),
    Dense(16, activation='relu'),
    Dense(8, activation='relu'),
    Dense(1)
])

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# ==========================
# 10. EARLY STOPPING
# ==========================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

# ==========================
# 11. ENTRENAMIENTO
# ==========================

model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=200,
    callbacks=[early_stop],
    verbose=1
)

# ==========================
# 12. GUARDAR
# ==========================

model.save("modelo_estres22.keras")
joblib.dump(scaler, "scaler_estres22.pkl")

print("Modelo FUTURO listo")