import pandas as pd
import joblib
import xgboost as xgb
import json
import os
from sklearn.impute import SimpleImputer

# =====================================================
# 1️⃣ Cargar modelo e imputador previamente entrenados
# =====================================================
modelo_path = "modelo_incendios_v1_SMOTE.joblib"
imputer_path = "imputer.joblib"

# Cargar las columnas originales
columnas_entrenamiento = joblib.load("columnas_entrenamiento.joblib")

# Cargar datos nuevos
df_nuevo = pd.read_csv("datos_nuevos.csv")

# Asegurar que tengan las mismas columnas (falta o sobran columnas)
df_nuevo = df_nuevo.reindex(columns=columnas_entrenamiento, fill_value=0)
print("🔄 Cargando modelo entrenado...")
modelo = joblib.load(modelo_path)

if os.path.exists(imputer_path):
    print("🔄 Cargando imputador entrenado...")
    imputer = joblib.load(imputer_path)
else:
    print("⚠️ No se encontró imputer guardado, se usará uno nuevo (menos preciso).")
    imputer = SimpleImputer(strategy='median')

# =====================================================
# 2️⃣ Cargar datos nuevos para predecir
# =====================================================
print(f"📄 Datos cargados: {df_nuevo.shape[0]} filas, {df_nuevo.shape[1]} columnas")

# Imputar valores faltantes (usando el mismo método que en el entrenamiento)
X_nuevo = imputer.transform(df_nuevo)

# =====================================================
# 3️⃣ Realizar predicciones
# =====================================================
umbral = 0.4  # podés ajustarlo si querés
y_proba = modelo.predict_proba(X_nuevo)[:, 1]
y_pred = (y_proba >= umbral).astype(int)

# =====================================================
# 4️⃣ Crear estructura de resultados
# =====================================================
resultados = [
    {
        "zona": int(i),
        "probabilidad_incendio": float(y_proba[i]),
        "prediccion": int(y_pred[i])
    }
    for i in range(len(y_proba))
]

# =====================================================
# 5️⃣ Guardar el resultado como archivo JSON
# =====================================================
ruta_salida = os.path.join("web", "public", "resultados.json")
os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)

with open(ruta_salida, "w", encoding="utf-8") as f:
    json.dump(resultados, f, indent=4, ensure_ascii=False)

print(f"\n✅ Predicciones generadas correctamente y guardadas en: {ruta_salida}")
