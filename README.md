# Test mlflow

Projeto para testar criação e seleção automática de melhores modelos para produção utilizando técnica de modelo desafiante e campeão.

O objetivo é focado em aprender sobre mlflow e suas funcionalidade. Não houve nenhum foco em desenvolver um bom modelo.

## Rodando o projeto

Para rodar o projeto é necessário executar o arquivo `simulation.py`, este arquivo é responsável por criar os modelos campeões (simulação da realidade) e a seleção de novos modelos.

Para criar a simulação foi utilizado a base de dados de vinhos. Os vinhos foram divididos em segmentos para representar diferentes modelos em produção, para facilitar a simulação.

No final da execução do script é gerado um servidor.

O arquivo `client_request.py` faz uma requisição para o servidor com os campos esperados pelo modelo. Como retorno recebemos a predição do modelo.