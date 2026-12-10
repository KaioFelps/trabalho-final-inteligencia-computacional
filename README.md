# Classificação de Símbolos Matemáticos

Esse trabalho prepara um pipeline para treinar e combinar modelos capazes
de classificar imagens de símbolos matemáticos — 1-9, +, -, * e ÷.

O conjunto de imagens para treinar e validar está disponível no [Kaggle](https://www.kaggle.com/datasets/amitamola/mathematics-symbols-data).

O projeto utiliza o gerenciador de pacotes e projeto *uv*. Portanto, utilize `uv sync` para instalar
as bibliotecas necessárias.

## 1. Extração de imagens
Para extrair imagens, foi utilizado o modelo DINOv2 (large) do Facebook — um vision transformer —,
disponibilizado no [Hugging Face](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).

As matrizes de características foram colocadas no diretório características/{test, train, val},
adotando a mesma estrutura do diretório do dataset.

Para executar essa etapa, utilize o comando `uv run python src/extract_features.py`.

[Utilizar o hugging face token no arquivo `.env` (copiando o `.env.example`) faz com que o modelo
funcione mais rápido.]

## 2. Treinamento

O código-fonte para o treinamento está localizado no script [`trainment.py`](./src/trainment.py).
Os conjuntos de validação e treinamento foram mesclados e utilizados para o treinamento, enquanto o
conjunto de teste foi utilizado para testar os modelos.

O treinamento utilizou cross-validation com 10 folds para todos os modelos, os quais estão listados
abaixo:

- K-NN com k variando entre 3, 5, 7, 11 e 13.
- SVM com kernel variando entre rbf, linear, poly e sigmoid.
- Random Forest (RF) com número de estimadores variando entre 50, 100, 200 e 300.
- Multilayer Perceptrons (MLP):
    - 1 camada oculta de 50 neurônios;
    - 1 camada oculta de 100 neurônios;
    - 2 camadas ocultas de 50 neurônios cada;
    - 1 camada oculta de 100 neurônios e outra de 50; e
    - 1 camada oculta de 256 neurônios, outra de 128 e uma terceira de 50.
- Árvore de Decisão (DT) com profundidade variando entre 3, 5, 10 e ilimitada.

Para executar essa etapa, utilize o comando `uv run python src/trainment.py`.

O script salva os modelos treinados em um cache dentro do diretório resultados,
assim paradas ininterruptas ou treinamentos posteriores evitam a necessidade de
retreinar os modelos quando o extrator utilizado já foi utilizado em treinamentos
anteriores.

> [!WARNING]
> Para rodar o treinamento novamente após alguma alteração, é necessário apagar o diretório
> `resultados/probs`, pois o treinamento armazena cache dos modelos e não repete o treinamento
> após armazenar o resultado nos arquivos `*.npz`.

## 3. Resultados

Após executar os passos acima, os resultados são colocados no diretório `resultados/`, e as
matrizes de confusão plotadas no diretório `resultados/matrizes/`.

- `resultados/ensembles.csv`: contém a tabela de resultados para diferentes combinações
    de classificadores (top 5, top 10, todos). Também diferencia por modelo de extração,
    no entanto somente o DINOv2 foi utilizado — era intenção dar suporte para mais de 1
    extrator.
- `resultados/individuais.csv`: contém as métricas individuais das tuplas de modelos
    (extrator, classificador) (novamente, apenas o DINOv2 foi avaliado como extrator).
- `resultados/matrizes/melhor_{ensemble,individual}_cv`: contém a matriz de confusão com base
    nos resultados do cross-validation (K-Fold).
- `resultados/matrizes/melhor_{ensemble,individual}_final`: contém a matriz de confusão com
    após testar com o dataset de teste (não utilizado no K-Fold).

### Resultados Obtidos Localmente

#### Modelos x Acurácia
| modelo | acurácia |
|:--- | :--- |
| K-NN com 3 vizinhos | 95.85% |
| K-NN com 5 vizinhos | 95.76% |
| K-NN com 7 vizinhos | 95.56% |
| K-NN com 11 vizinhos | 94.95% |
| K-NN com 13 vizinhos | 94.72% |
| SVM com kernel radial/gaussiano | 98.75% |
| SVM com kernel linear | 97.44% |
| SVM com kernel polinomial | 98.78% |
| SVM com kernel sigmoid | 89.62% |
| Random Forest com 50 DTs | 93.82% |
| Random Forest com 100 DTs | 94.54% |
| Random Forest com 200 DTs | 95.00% |
| Random Forest com 300 DTs | 95.14% |
| Multilayer Perceptron (MLP) 1 camada oculta com 50 neurônios | 98.05% |
| Multilayer Perceptron com 1 camada (oculta) de 100 (neurônios) | 98.54% |
| Multilayer Perceptron com 2 camadas de 50 cada | 98.06% |
| Multilayer Perceptron com 1 camada de 100 e 1 camada de 50 | 98.47% |
| Multilayer Perceptron com 1 camada de 256, 1 de 128 e 1 de 50 | 98.65% |
| Decision Tree (DT) sem limite de profundidade | 74.37% |
| Decision Tree com 3 níveis de profundidade | 33.39% |
| Decision Tree com 5 níveis | 46.86% |
| Decision Tree com 10 níveis | 67.54% |

####  Top 10 individuais
| modelo | acurácia no CV | acurácia no conjunto de teste | f1-score no CV | f1-score no conjunto de teste |
| ---: | :--- | :--- | :--- | :--- |
| SVM com kernel polinomial         | 98.78 | 98.94 | 98.79 | 98.96
| SVM com kernel radial/gaussiano   | 98.75 | 98.99 | 98.76 | 99.01
| MLP (256, 128, 50)                | 98.65 | 99.14 | 98.67 | 99.14
| MLP (100)                         | 98.54 | 98.67 | 98.55 | 98.69
| MLP (100, 50)                     | 98.47 | 98.71 | 98.49 | 98.74
| MLP (50, 50)                      | 98.06 | 98.51 | 98.08 | 98.53
| MLP (50)                          | 98.05 | 98.39 | 98.07 | 98.44
| SVM com kernel linear             | 97.44 | 97.59 | 97.47 | 97.61
| K-NN com 3 vizinhos               | 95.85 | 96.34 | 95.87 | 96.37
| K-NN com 5 vizinhos               | 95.76 | 96.15 | 95.79 | 96.18

#### Ensembles (combinação de classificadores)
grupo | qtd. de modelos | regra de decisão |  acurácia no CV  |  f1-score no CV | acurácia no conjunto de teste | f1-score no conjunto de teste
---: | :--- | :--- | :--- | :--- | :--- | :--- 
Top 5               | 5     |   media | 99.07 | 99.08 | 99.31 | 99.31
Top 5               | 5     | produto | 99.07 | 99.08 | 99.22 | 99.22
Top 5               | 5     |    voto | 99.06 | 99.07 | 99.25 | 99.26
Top 10              | 10    |   media | 99.04 | 99.05 | 99.25 | 99.26
Top 10              | 10    |    voto | 99.00 | 99.01 | 99.14 | 99.15
Top 10              | 10    | produto | 98.99 | 99.00 | 99.09 | 99.09
Top 5               | 5     |  maximo | 98.96 | 98.97 | 99.16 | 99.16
Todos (DINOv2)      | 22    |   media | 98.86 | 98.88 | 99.01 | 99.02
Top 10              | 10    |  maximo | 98.75 | 98.76 | 98.94 | 98.95
Todos (DINOv2)      | 22    | produto | 98.57 | 98.58 | 98.79 | 98.81
Todos (DINOv2)      | 22    |    voto | 98.18 | 98.21 | 98.26 | 98.30
Todos (DINOv2)      | 22    |  maximo | 85.13 | 85.03 | 85.38 | 85.40