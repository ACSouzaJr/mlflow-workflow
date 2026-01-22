# %%
import mlflow

import pandas as pd
import numpy as np

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression

from mlflow.tracking import MlflowClient
# %%
# setup mlflow
mlflow.set_tracking_uri("http://localhost:5000")
client = MlflowClient()

# %%
# load wine dataset
df = load_wine(as_frame=True).frame
df.head()
# %%
# Criando "Segmentos" baseados no teor alcoólico para simular diferentes grupos de modelos
df['segment'] = pd.qcut(df['alcohol'], q=3, labels=['low_alcohol', 'med_alcohol', 'high_alcohol'])
segments = df['segment'].unique()

# %%
class WineThresholdWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, model, threshold=0.8):
        self.model = model
        self.threshold = threshold

    def predict(self, context, model_input):
        # Obtém as probabilidades: [[0.1, 0.7, 0.2], ...]
        probs = self.model.predict_proba(model_input)
        
        results = []
        for p in probs:
            max_p = np.max(p)
            label = np.argmax(p)
            
            # Se a confiança for maior que o threshold, retorna a classe
            # Caso contrário, retorna um marcador de "Dúvida" (-1)
            if max_p >= self.threshold:
                results.append({"label": int(label), "probability": float(max_p)})
            else:
                results.append({"label": -1, "probability": float(max_p), "status": "low_confidence"})
        
        return pd.DataFrame(results)
    
# %%
input_example = pd.DataFrame(df.drop(columns=['target', 'segment']).iloc[:5])
output_example = pd.DataFrame({
    "label": [1, 0, -1, 2, 1],
    "probability": [0.9, 0.85, 0.6, 0.95, 0.8],
    "status": [None, None, "low_confidence", None, None]
})
# %%
def train_initial_champion(segment_name):
    print(f"--- Treinando Champion Inicial para: {segment_name} ---")
    
    # Filtrar e preparar dados
    data = df[df['segment'] == segment_name].copy()
    X = data.drop(columns=['target', 'segment'])
    y = data['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model_name = f"model_segment_{segment_name.lower()}"
    
    with mlflow.start_run(run_name=f"Champion_Initial_{segment_name}"):
        mlflow.sklearn.autolog()
        # Treinando um modelo simples
        clf = LogisticRegression(max_iter=200)
        clf.fit(X_train, y_train)
        
        # Avaliação
        y_pred = clf.predict(X_test)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Log no MLflow
        mlflow.log_param("segment", segment_name)
        mlflow.log_metric("f1_score", f1)
        
        # Registro do modelo
        wrapped_model = WineThresholdWrapper(clf, threshold=0.85)
        model_info = mlflow.pyfunc.log_model(python_model=wrapped_model, registered_model_name=model_name, input_example=input_example, signature=mlflow.models.infer_signature(input_example, output_example))
        
        # Definir como Champion usando Aliases
        client.set_registered_model_alias(model_name, "champion", model_info.registered_model_version)
        print(f"Modelo {model_name} v{model_info.registered_model_version} definido como @champion com F1: {f1:.4f}")
    
# %%
for segment in segments:
    train_initial_champion(segment)

# %%
def evaluate_wine_challenger(segment_name):
    print(f"\n--- Desafiando Segmento: {segment_name} ---")
    model_name = f"model_segment_{segment_name.lower()}"
    
    # Recuperar o Champion atual
    champion_ver = client.get_model_version_by_alias(model_name, "champion")
    champion_run = client.get_run(champion_ver.run_id)
    champion_f1 = champion_run.data.metrics['f1_score']

    # Treinar o Challenger (Modelo Robusto)
    data = df[df['segment'] == segment_name].copy()
    X = data.drop(columns=['target', 'segment'])
    y = data['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run(run_name=f"Challenger_Run_{segment_name}"):
        mlflow.sklearn.autolog()

        # Modelo Challenger potente
        challenger_clf = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42)
        challenger_clf.fit(X_train, y_train)
        
        challenger_f1 = f1_score(y_test, challenger_clf.predict(X_test), average='weighted')
        mlflow.log_metric("f1_score", challenger_f1)
        mlflow.log_param("segment", segment_name)
        
        wrapped_challenger = WineThresholdWrapper(challenger_clf, threshold=0.85)
        new_ver = mlflow.pyfunc.log_model(python_model=wrapped_challenger, registered_model_name=model_name, input_example=input_example, signature=mlflow.models.infer_signature(input_example, output_example))
        
        # Lógica de Promoção
        if challenger_f1 > champion_f1:
            print(f"🔥 SUCESSO! Novo Champion em {segment_name}: {challenger_f1:.4f} > {champion_f1:.4f}")
            client.set_registered_model_alias(model_name, "champion", new_ver.registered_model_version)
        else:
            print(f"🛡️ FALHA: O Champion resistiu em {segment_name} ({champion_f1:.4f})")
# %%
for segment in segments:
    evaluate_wine_challenger(segment)
# %%
# Servindo o modelo da "model_segment_high_alcohol" que está marcado como champion
# todos podem ser servidos de forma similar ou pode ser utilizado sagemaker multi model endpoint
!mlflow models serve -m "models:/model_segment_high_alcohol@champion" --port 5001 --host 0.0.0.0 --no-conda
# %%
