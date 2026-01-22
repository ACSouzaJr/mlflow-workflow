
# Projeto de Workflow com MLflow

Este projeto tem como objetivo demonstrar, de forma prática, a criação, gerenciamento e seleção automática de modelos de machine learning para produção, utilizando o MLflow. O foco está no aprendizado e experimentação das funcionalidades do MLflow, especialmente no contexto de seleção de modelos utilizando as estratégias de "modelo campeão" e "modelo desafiante" (champion-challenger).

**Atenção:** O propósito deste repositório é didático. Não há preocupação com a performance dos modelos, mas sim com a estrutura e automação do fluxo de trabalho.


## Sobre o Projeto

O projeto simula um ambiente de produção onde diferentes modelos de machine learning são treinados, avaliados e promovidos automaticamente. O fluxo contempla:

- **Treinamento e registro de modelos:** Utilizando a base de dados de vinhos, os dados são segmentados para representar diferentes cenários/modelos em produção.
- **Seleção automática de modelos:** Implementação da lógica de promoção de modelos, onde um novo modelo "desafiante" pode substituir o modelo "campeão" vigente, caso apresente melhor desempenho.
- **Serviço de inferência:** Ao final da simulação, um servidor é iniciado para servir o modelo campeão selecionado.
- **Cliente de teste:** O script `client_request.py` realiza uma requisição ao servidor, enviando os campos esperados pelo modelo e recebendo como resposta, a classe predita e a probabilidade associada.

## Como rodar o projeto

Siga o passo a passo abaixo para executar o projeto corretamente:

1. **Crie um ambiente virtual e Instale as dependências:**
	O projeto utiliza o [uv](https://github.com/astral-sh/uv) para gerenciamento rápido de dependências. 
	Para instalar as dependências do projeto:
	```bash
	uv sync
	```
2. **Inicie o servidor local do MLflow:**
    O servidor ficará disponível na URL http://localhost:5000
	```bash
	uv run mlflow ui
	```

3. **Execute a simulação e inicie o servidor:**
	O script `simulation.py` treina os modelos, faz a seleção automática e inicia o servidor de inferência (por padrão, na porta 5001):
	```bash
	uv run simulation.py
	```
	> O servidor ficará aguardando requisições na URL http://localhost:5001

4. **Faça uma requisição de teste ao modelo:**
	O script `client_request.py` envia uma requisição para o servidor e exibe a resposta:
	```bash
	uv run client_request.py
	```

5. **(Opcional) Acesse artefatos e resultados:**
	- Os artefatos dos modelos ficam salvos na pasta `mlartifacts/`.
	- Você pode explorar os arquivos HTML e outros artefatos gerados para análise pela ui do mlflow http://localhost:5000

---

Com esses passos, é possível executar todo o fluxo de treinamento, seleção e inferência de modelos utilizando MLflow de ponta a ponta.