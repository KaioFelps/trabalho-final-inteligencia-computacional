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
