"""
Script gerado pelo Gemini pra plotar as tabelas de resultados (do README.md)
como gráficos para colocar nos slides
"""


from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import seaborn as sns

# ==============================================================================
# 1. DADOS ESTÁTICOS (HARDCODED)
# ==============================================================================

modelos_acuracia = {
    "K-NN (3 vizinhos)": 95.85,
    "K-NN (5 vizinhos)": 95.76,
    "K-NN (7 vizinhos)": 95.56,
    "K-NN (11 vizinhos)": 94.95,
    "K-NN (13 vizinhos)": 94.72,
    "SVM (Radial/Gaussiano)": 98.75,
    "SVM (Linear)": 97.44,
    "SVM (Polinomial)": 98.78,
    "SVM (Sigmoid)": 89.62,
    "Random Forest (50 DTs)": 93.82,
    "Random Forest (100 DTs)": 94.54,
    "Random Forest (200 DTs)": 95.00,
    "Random Forest (300 DTs)": 95.14,
    "MLP (50)": 98.05,
    "MLP (100)": 98.54,
    "MLP (50, 50)": 98.06,
    "MLP (100, 50)": 98.47,
    "MLP (256, 128, 50)": 98.65,
    "Decision Tree (sem limite)": 74.37,
    "Decision Tree (3 níveis)": 33.39,
    "Decision Tree (5 níveis)": 46.86,
    "Decision Tree (10 níveis)": 67.54,
}

top10_individuais = {
    "SVM (Polinomial)":       {"cv_acc": 98.78, "test_acc": 98.94, "cv_f1": 98.79, "test_f1": 98.96},
    "SVM (Radial/Gaussiano)": {"cv_acc": 98.75, "test_acc": 98.99, "cv_f1": 98.76, "test_f1": 99.01},
    "MLP (256, 128, 50)":     {"cv_acc": 98.65, "test_acc": 99.14, "cv_f1": 98.67, "test_f1": 99.14},
    "MLP (100)":              {"cv_acc": 98.54, "test_acc": 98.67, "cv_f1": 98.55, "test_f1": 98.69},
    "MLP (100, 50)":          {"cv_acc": 98.47, "test_acc": 98.71, "cv_f1": 98.49, "test_f1": 98.74},
    "MLP (50, 50)":           {"cv_acc": 98.06, "test_acc": 98.51, "cv_f1": 98.08, "test_f1": 98.53},
    "MLP (50)":               {"cv_acc": 98.05, "test_acc": 98.39, "cv_f1": 98.07, "test_f1": 98.44},
    "SVM (Linear)":           {"cv_acc": 97.44, "test_acc": 97.59, "cv_f1": 97.47, "test_f1": 97.61},
    "K-NN (3 vizinhos)":      {"cv_acc": 95.85, "test_acc": 96.34, "cv_f1": 95.87, "test_f1": 96.37},
    "K-NN (5 vizinhos)":      {"cv_acc": 95.76, "test_acc": 96.15, "cv_f1": 95.79, "test_f1": 96.18},
}

ensembles = {
    "Top 5 (média)":             {"cv_acc": 99.07, "cv_f1": 99.08, "test_acc": 99.31, "test_f1": 99.31},
    "Top 5 (produto)":           {"cv_acc": 99.07, "cv_f1": 99.08, "test_acc": 99.22, "test_f1": 99.22},
    "Top 5 (voto)":              {"cv_acc": 99.06, "cv_f1": 99.07, "test_acc": 99.25, "test_f1": 99.26},
    "Top 10 (média)":            {"cv_acc": 99.04, "cv_f1": 99.05, "test_acc": 99.25, "test_f1": 99.26},
    "Top 10 (voto)":             {"cv_acc": 99.00, "cv_f1": 99.01, "test_acc": 99.14, "test_f1": 99.15},
    "Top 10 (produto)":          {"cv_acc": 98.99, "cv_f1": 99.00, "test_acc": 99.09, "test_f1": 99.09},
    "Top 5 (máximo)":            {"cv_acc": 98.96, "cv_f1": 98.97, "test_acc": 99.16, "test_f1": 99.16},
    "Todos DINOv2 (média)":      {"cv_acc": 98.86, "cv_f1": 98.88, "test_acc": 99.01, "test_f1": 99.02},
    "Top 10 (máximo)":           {"cv_acc": 98.75, "cv_f1": 98.76, "test_acc": 98.94, "test_f1": 98.95},
    "Todos DINOv2 (produto)":    {"cv_acc": 98.57, "cv_f1": 98.58, "test_acc": 98.79, "test_f1": 98.81},
    "Todos DINOv2 (voto)":       {"cv_acc": 98.18, "cv_f1": 98.21, "test_acc": 98.26, "test_f1": 98.30},
    "Todos DINOv2 (máximo)":     {"cv_acc": 85.13, "cv_f1": 85.03, "test_acc": 85.38, "test_f1": 85.40},
}

# ==============================================================================
# 2. CONFIGURAÇÃO VISUAL GLOBAL (ESTILO SLIDES)
# ==============================================================================

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.facecolor": "#FFFFFF",
    "figure.facecolor": "#FFFFFF",
    "grid.color": "#F3E5AB",      # Grade bem suave em tom creme/amarelo
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
    "text.color": "#2B2B2B",
    "axes.labelcolor": "#2B2B2B",
    "xtick.color": "#444444",
    "ytick.color": "#2B2B2B",
})

COR_MARGEM = "#F4A261"  # Âmbar/amarelo-alaranjado para a moldura dos slides


def estilizar_eixos_e_margem(fig, ax, titulo, subtitulo=""):
    """Aplica título, limpa bordas internas e adiciona moldura externa em tom amarelo."""
    ax.set_title(titulo, fontsize=16, fontweight="bold", loc="left", pad=22, color="#1F1F1F")
    if subtitulo:
        ax.text(0, 1.015, subtitulo, transform=ax.transAxes, fontsize=11, color="#666666")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COR_MARGEM)
    ax.spines["bottom"].set_color(COR_MARGEM)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)

    # Moldura externa sutil na imagem inteira (ideal para destacar em slides brancos)
    rect = patches.Rectangle(
        (0.005, 0.005), 0.99, 0.99,
        transform=fig.transFigure,
        linewidth=3,
        edgecolor=COR_MARGEM,
        facecolor="none",
        zorder=10,
    )
    fig.patches.append(rect)


# ==============================================================================
# 3. GRÁFICO 1: TODOS OS MODELOS X ACURÁCIA
# ==============================================================================

def plot_todos_modelos():
    df = pd.DataFrame(list(modelos_acuracia.items()), columns=["Modelo", "Acurácia"])
    df = df.sort_values("Acurácia", ascending=True)  # Maior no topo

    fig, ax = plt.subplots(figsize=(12, 9), dpi=300)

    # Mapeia os valores para o degradê Amarelo -> Laranja -> Vermelho
    cmap = plt.get_cmap("YlOrRd")
    norm = plt.Normalize(vmin=25, vmax=102)
    cores = cmap(norm(df["Acurácia"].values))

    bars = ax.barh(df["Modelo"], df["Acurácia"], color=cores, edgecolor="#D97706", linewidth=0.6, height=0.72)

    for bar in bars:
        largura = bar.get_width()
        ax.text(
            largura + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{largura:.2f}%",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#333333",
        )

    ax.set_xlim(0, 108)
    ax.set_xlabel("Acurácia (%)", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("")
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)

    estilizar_eixos_e_margem(
        fig, ax,
        "Comparativo Geral: Modelos x Acurácia",
        "Desempenho de todos os 22 classificadores individuais avaliados"
    )

    plt.tight_layout(pad=2.0)
    plt.savefig("resultados/slides/grafico_1_todos_modelos.png", dpi=300, facecolor="#FFFFFF")
    plt.close()


# ==============================================================================
# 4. GRÁFICO 2: TOP 10 INDIVIDUAIS (CV vs TESTE)
# ==============================================================================

def plot_top10():
    df = pd.DataFrame.from_dict(top10_individuais, orient="index").reset_index()
    df.rename(columns={"index": "Modelo"}, inplace=True)
    df = df.iloc[::-1]  # Inverte para o 1º lugar ficar no topo

    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=300)

    y = np.arange(len(df))
    altura = 0.38

    cor_cv = "#FFB703"     # Amarelo ouro
    cor_teste = "#D62828"  # Vermelho intenso

    b1 = ax.barh(y - altura / 2, df["cv_acc"], height=altura, label="Acurácia no CV", color=cor_cv, edgecolor="#B45309", linewidth=0.6)
    b2 = ax.barh(y + altura / 2, df["test_acc"], height=altura, label="Acurácia no Teste", color=cor_teste, edgecolor="#7F1D1D", linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.06, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=8.8, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(df["Modelo"], fontsize=10.5)
    ax.set_xlim(94.5, 100.2)  # Zoom para evidenciar diferenças finas entre os melhores
    ax.set_xlabel("Acurácia (%)", fontsize=12, fontweight="bold", labelpad=10)
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=COR_MARGEM, fontsize=10.5)

    estilizar_eixos_e_margem(
        fig, ax,
        "Top 10 Modelos Individuais: Validação Cruzada vs. Teste",
        "Eixo X ampliado (94.5% a 100%) para destacar a diferença de performance"
    )

    plt.tight_layout(pad=2.0)
    plt.savefig("resultados/slides/grafico_2_top10_individuais.png", dpi=300, facecolor="#FFFFFF")
    plt.close()


# ==============================================================================
# 5. GRÁFICO 3: ENSEMBLES (CV vs TESTE)
# ==============================================================================

def plot_ensembles():
    df = pd.DataFrame.from_dict(ensembles, orient="index").reset_index()
    df.rename(columns={"index": "Ensemble"}, inplace=True)
    df = df.iloc[::-1]  # Melhor no topo

    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)

    y = np.arange(len(df))
    altura = 0.38

    cor_cv = "#FB8500"     # Laranja vibrante
    cor_teste = "#B91C1C"  # Vermelho escuro

    b1 = ax.barh(y - altura / 2, df["cv_acc"], height=altura, label="Acurácia no CV", color=cor_cv, edgecolor="#9A3412", linewidth=0.6)
    b2 = ax.barh(y + altura / 2, df["test_acc"], height=altura, label="Acurácia no Teste", color=cor_teste, edgecolor="#7F1D1D", linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.15, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=8.8, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(df["Ensemble"], fontsize=10.5)
    ax.set_xlim(82, 101.5)
    ax.set_xlabel("Acurácia (%)", fontsize=12, fontweight="bold", labelpad=10)
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=COR_MARGEM, fontsize=10.5)

    estilizar_eixos_e_margem(
        fig, ax,
        "Ensembles (Combinação de Classificadores): CV vs. Teste",
        "Comparação por grupo de modelos e regra de decisão (média, produto, voto e máximo)"
    )

    plt.tight_layout(pad=2.0)
    plt.savefig("resultados/slides/grafico_3_ensembles.png", dpi=300, facecolor="#FFFFFF")
    plt.close()


if __name__ == "__main__":
    Path("resultados/slides").mkdir(parents=True, exist_ok=True)
    plot_todos_modelos()
    plot_top10()
    plot_ensembles()
    print("Gráficos gerados com sucesso!")