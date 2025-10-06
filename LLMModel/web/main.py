from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import json
import os
from pydantic import BaseModel
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.impute import SimpleImputer

app = FastAPI()

# Configurar CORS para permitir solicitudes desde tu app Next.js
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción, limita esto a tu dominio
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rutas de los archivos del modelo
modelo_path = "modelo_incendios_v1_SMOTE.joblib"
imputer_path = "imputer.joblib"
columnas_path = "columnas_entrenamiento.joblib"

# Cargar el modelo y el imputador al iniciar la aplicación
modelo = joblib.load(modelo_path)
columnas_entrenamiento = joblib.load(columnas_path)

if os.path.exists(imputer_path):
    imputer = joblib.load(imputer_path)
else:
    imputer = SimpleImputer(strategy='median')

class PredictionRequest(BaseModel):
    polygon: dict  # GeoJSON polygon

@app.get("/")
def read_root():
    return {"status": "API running"}

@app.get("/api/predictions")
def get_predictions():
    """Endpoint para obtener las predicciones precalculadas"""
    try:
        ruta_salida = os.path.join("public", "resultados.json")
        with open(ruta_salida, "r", encoding="utf-8") as f:
            resultados = json.load(f)
        return resultados
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/predict")
def predict(request: PredictionRequest):
    """Endpoint para realizar predicciones basadas en un polígono"""
    try:
        # Aquí procesarías el polígono para extraer características
        # Por simplicidad, usaremos datos de ejemplo
        datos_ejemplo = pd.DataFrame([{col: 0 for col in columnas_entrenamiento}])
        
        # Imputar valores faltantes
        X_nuevo = imputer.transform(datos_ejemplo)
        
        # Realizar predicciones
        umbral = 0.4
        y_proba = modelo.predict_proba(X_nuevo)[:, 1]
        y_pred = (y_proba >= umbral).astype(int)
        
        return {
            "probabilidad_incendio": float(y_proba[0]),
            "prediccion": int(y_pred[0])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)