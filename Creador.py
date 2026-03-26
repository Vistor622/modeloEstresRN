import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

df = pd.read_csv("estres_estudiantes100.csv")

df.columns = df.columns.str.strip().str.replace("\n", "").str.replace('"', '')

df = df.drop(columns=[
    "ID",
    "Hora de inicio",
    "Hora de finalización",
    "Correo electrónico",
    "Nombre",
    "Hora de la última modificación"
], errors='ignore')

df = df.dropna()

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

target_col = df.columns[-1]

media_estres = df[target_col].mean()

joblib.dump(media_estres, "media_estres.pkl")

print("Media de estrés guardada:", media_estres)

df["estres_futuro"] = df[target_col] + (df["Semestre"] * 0.1)
df["estres_futuro"] = df["estres_futuro"].clip(1, 5)

X = df.drop(columns=[target_col, "estres_futuro", "¿En qué semestre te encuentras actualmente?"])
y = df["estres_futuro"]

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)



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

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=200,
    callbacks=[early_stop],
    verbose=1
)


y_pred = model.predict(X_test).flatten()

plt.figure()
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("Curva de pérdida")
plt.xlabel("Épocas")
plt.ylabel("MSE")
plt.legend()
plt.grid()
plt.show()

plt.figure()
plt.plot(history.history["mae"], label="Train MAE")
plt.plot(history.history["val_mae"], label="Val MAE")
plt.title("Error absoluto medio")
plt.xlabel("Épocas")
plt.ylabel("MAE")
plt.legend()
plt.grid()
plt.show()

plt.figure()
plt.scatter(y_test, y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()])
plt.title("Real vs Predicho")
plt.xlabel("Real")
plt.ylabel("Predicho")
plt.grid()
plt.show()

plt.figure()
corr = df.corr(numeric_only=True)
plt.imshow(corr)
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title("Matriz de correlación")
plt.show()

model.save("modelo_estres3.keras")
joblib.dump(scaler, "scaler_estres3.pkl")

print("Media de estrés guardada:", media_estres)
print("Modelo FUTURO listo")