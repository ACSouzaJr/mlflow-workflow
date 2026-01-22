# %%

import mlflow

import pandas as pd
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
df['segment'] = pd.qcut(df['alcohol'], q=5, labels=[f'alcohol_level_{i+1}' for i in range(5)])
segments = df['segment'].unique()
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
        model_info = mlflow.sklearn.log_model(clf, "model", registered_model_name=model_name)
        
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
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    with mlflow.start_run(run_name=f"Challenger_Run_{segment_name}"):
        mlflow.sklearn.autolog()

        # Modelo Challenger potente
        challenger_clf = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42)
        challenger_clf.fit(X_train, y_train)
        
        challenger_f1 = f1_score(y_test, challenger_clf.predict(X_test), average='weighted')
        mlflow.log_metric("f1_score", challenger_f1)
        mlflow.log_param("segment", segment_name)
        
        new_ver = mlflow.sklearn.log_model(challenger_clf, "model", registered_model_name=model_name)
        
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
# Servindo o modelo da "model_segment_alcohol_level_1" que está marcado como champion
# todos podem ser servidos de forma similar ou pode ser utilizado sagemaker multi model endpoint
!mlflow models serve -m "models:/model_segment_alcohol_level_1@champion" --port 5001 --host 0.0.0.0 --no-conda
# %%
