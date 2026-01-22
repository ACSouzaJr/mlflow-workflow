import requests
import json

# Dados de exemplo (baseados nas features do dataset Wine)
# 13 atributos químicos
data = {
    "dataframe_split": {
        "columns": [
            "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", 
            "total_phenols", "flavanoids", "nonflavanoid_phenols", 
            "proanthocyanins", "color_intensity", "hue", 
            "od280/od315_of_diluted_wines", "proline"
        ],
        "data": [[13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050]]
    }
}

url = "http://127.0.0.1:5001/invocations"
headers = {"Content-Type": "application/json"}

response = requests.post(url, data=json.dumps(data), headers=headers)

if response.status_code == 200:
    print(f"Previsão da Classe: {response.json()}")
else:
    print(f"Erro: {response.text}")