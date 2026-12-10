"""
Treina e avalia os classificadores (modelos) com as características extraídas.

Para cada extrator encontrado em caracteristicas/<conjunto>/<extrator>.csv:
  1. 10-fold estratificado (StratifiedKFold, que garante a proporção especificada
     em todas as execuções) nos conjuntos de treino (train e val) e gera as probabilidades
     com o conjunto deixado de fora (out-of-fold) para cada classificador
  2. Treino final com todos os dados de treino e predição no conjunto final
  3. Ensembles por combinação das probabilidades

Saídas (no diretório resultados/):
  individuais.csv     acurácia/F1 de cada par (extrator, classificador)
  ensembles.csv       acurácia/F1 de cada ensemble
  probs/              probabilidades salvas (pra cache, ou seja, não retreina o que já existe)
  matrizes/           matrizes de confusão em porcentagem
"""

import time
import warnings
import matplotlib
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
 
 
matplotlib.use("Agg")  # serve pra salvar as figuras sem abrir janela
 
# serve pra tirar uns warnings chatos q lotam o terminal
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
 
 
ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = ROOT / "caracteristicas"
RESULTS_DIR = ROOT / "resultados"
 
CV_DATASETS = ["train", "val"]
FINAL_DATASET = "test"
 
N_FOLDS = 10
SEED = 42
# permite paralelismo nos folds
N_JOBS = -1
 
# máximo de imagens usadas no 10-fold (amostra estratificada de train + val)
# (o conjunto final (test) continua sendo usado inteiro)
# None tira o limite
MAX_CV_SAMPLES = None
 
# numero de componentes do PCA (reduz as features antes dos classificadores).
# pq utilizar todos os atributos demora um tempo que eu não tenho 🕊️
PCA_COMPONENTS = 128
 
# memória (em MB) que o SVM pode usar pra guardar contas do kernel já feitas
# não muda o resultado, só deixa o treino mais rápido pq evita refazer alguns calculos
SVM_CACHE_MB = 1000
 
PARAMS_GRID = {
    # k-NN
    "knn3": KNeighborsClassifier(n_neighbors=3),
    "knn5": KNeighborsClassifier(n_neighbors=5),
    "knn7": KNeighborsClassifier(n_neighbors=7),
    "knn11": KNeighborsClassifier(n_neighbors=11),
    "knn13": KNeighborsClassifier(n_neighbors=13),
 
    # SVM precisa de probability=True para ter predict_proba
    "svm_rbf": SVC(kernel="rbf", probability=True, cache_size=SVM_CACHE_MB, random_state=SEED),
    "svm_linear": SVC(kernel="linear", probability=True, cache_size=SVM_CACHE_MB, random_state=SEED),
    "svm_poly": SVC(kernel="poly", probability=True, cache_size=SVM_CACHE_MB, random_state=SEED),
    "svm_sigmoid": SVC(kernel="sigmoid", probability=True, cache_size=SVM_CACHE_MB, random_state=SEED),
 
    # Random Forest
    "rf50": RandomForestClassifier(n_estimators=50, random_state=SEED),
    "rf100": RandomForestClassifier(n_estimators=100, random_state=SEED),
    "rf200": RandomForestClassifier(n_estimators=200, random_state=SEED),
    "rf300": RandomForestClassifier(n_estimators=300, random_state=SEED),
 
    # MLP (Multilayer Perceptron)
    "mlp_50": MLPClassifier((50,), max_iter=500, random_state=SEED),
    "mlp_100": MLPClassifier((100,), max_iter=500, random_state=SEED),
    "mlp_50_50": MLPClassifier((50, 50), max_iter=500, random_state=SEED),
    "mlp_100_50": MLPClassifier((100, 50), max_iter=500, random_state=SEED),
    "mlp_256_128_50": MLPClassifier((256, 128, 50), max_iter=500, random_state=SEED),
 
    # Árvore de Decisão
    "dt_inf": DecisionTreeClassifier(max_depth=None, random_state=SEED),
    "dt_d3": DecisionTreeClassifier(max_depth=3, random_state=SEED),
    "dt_d5": DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "dt_d10": DecisionTreeClassifier(max_depth=10, random_state=SEED),
}
 
 
def build_pipeline(model):
    """Constrói o pipeline pro `model`."""
    # colocamos o normalizador z-score só dentro do pipeline pra que ele seja
    # aplicado só durante os folds, evitando vazamento de dados
    steps = [("scaler", StandardScaler())]
 
    # o PCA também fica dentro do pipeline pelo mesmo motivo: ele é ajustado só
    # com o treino de cada fold
    if PCA_COMPONENTS is not None:
        steps.append(("pca", PCA(n_components=PCA_COMPONENTS, random_state=SEED)))
 
    steps.append(("clf", model))
    return Pipeline(steps)
 
 
def list_extractors():
    """Extratores com CSV em todos os conjuntos (ex.: dinov2, resnet50...)."""
    conjuntos = CV_DATASETS + [FINAL_DATASET]
    nomes = [{p.stem for p in (FEATURES_DIR / c).glob("*.csv")} for c in conjuntos]
    return sorted(set.intersection(*nomes))
 
 
def load(extractor, datasets):
    """Junta os CSVs dos conjuntos e ordena por image_path (mesma ordem em todo extrator)."""
    df = pd.concat(
        [pd.read_csv(FEATURES_DIR / set / f"{extractor}.csv") for set in datasets],
        ignore_index=True,
    )
 
    df = df.sort_values("image_path").reset_index(drop=True)
    X = df.drop(columns=["image_path", "label"]).to_numpy(dtype=np.float32)
    
    return X, df["label"].to_numpy(), df["image_path"].to_numpy()
 
 
def metrics_per_fold(y, pred, folds):
    """Média e desvio da acurácia e do F1 (macro) entre os folds, em %."""
    accs = [accuracy_score(y[te], pred[te]) * 100 for _, te in folds]
    f1s = [f1_score(y[te], pred[te], average="macro") * 100 for _, te in folds]
 
    return np.mean(accs), np.std(accs), np.mean(f1s), np.std(f1s)
 
 
def final_metrics(y, pred):
    return accuracy_score(y, pred) * 100, f1_score(y, pred, average="macro") * 100
 
 
def plot_matrix(y, pred, classes, title, file):
    conf_matrix = confusion_matrix(y, pred, labels=range(len(classes)), normalize="true") * 100
    amount_of_classes = len(classes)
 
    fig, ax = plt.subplots(figsize=(0.7 * amount_of_classes + 3, 0.7 * amount_of_classes + 2))
    im = ax.imshow(conf_matrix, cmap="Blues", vmin=0, vmax=100)
    fig.colorbar(im, ax=ax, label="%")
    ax.set_xticks(range(amount_of_classes), classes, rotation=45, ha="right")
    ax.set_yticks(range(amount_of_classes), classes)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(title)
 
    for i in range(amount_of_classes):
        for j in range(amount_of_classes):
            if conf_matrix[i, j] >= 0.05:
                cor = "white" if conf_matrix[i, j] > 50 else "black"
                ax.text(j, i, f"{conf_matrix[i, j]:.1f}", ha="center", va="center", fontsize=7, color=cor)
 
    fig.tight_layout()
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=200)
    plt.close(fig)
 
 
def sample_cv_indices(y_cv_txt):
    """Índices da amostra estratificada usada no 10-fold (ou todos, se couber)."""
    indices = np.arange(len(y_cv_txt))
 
    if MAX_CV_SAMPLES is None or len(indices) <= MAX_CV_SAMPLES:
        return indices
 
    # stratify mantém a mesma proporção de cada classe que tinha na base inteira
    indices, _ = train_test_split(
        indices, train_size=MAX_CV_SAMPLES, stratify=y_cv_txt, random_state=SEED
    )
    # ordena de volta pra manter a ordem por image_path
    return np.sort(indices)
 
 
def individually_train(extractor, cv, le, cv_indices):
    """Retorna { nome_modelo: (proba_oof, proba_final) } usando os arquivos que foram salvos como cache"""
    X_cv, y_cv_txt, paths_cv = load(extractor, CV_DATASETS)
    # mesmos índices em todo extrator => mesmas imagens (todos estão ordenados por image_path)
    X_cv, y_cv_txt, paths_cv = X_cv[cv_indices], y_cv_txt[cv_indices], paths_cv[cv_indices]
    X_fin, _y_fin_txt, paths_fin = load(extractor, [FINAL_DATASET])
    y_cv = le.transform(y_cv_txt)
 
    probs = {}
    for name, model in PARAMS_GRID.items():
        cache = RESULTS_DIR / "probs" / extractor / f"{name}.npz"
        if cache.exists():
            data = np.load(cache)
            probs[name] = (data["oof"], data["final"])
            print(f"  {name:12s} (cache)")
            continue
 
        start = time.time()
        pipe = build_pipeline(model)
        partition_out_of_fold = cross_val_predict(pipe, X_cv, y_cv, cv=cv, method="predict_proba", n_jobs=N_JOBS)
        final_trained_model = clone(pipe).fit(X_cv, y_cv).predict_proba(X_fin)
 
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, oof=partition_out_of_fold, final=final_trained_model)
        probs[name] = (partition_out_of_fold, final_trained_model)
 
        accuracy = accuracy_score(y_cv, partition_out_of_fold.argmax(1)) * 100
        elapsed = time.time() - start
        print(f"  {name:12s} CV acc = {accuracy:.2f}%  ({elapsed / 60:.1f} min)")
 
    return probs, paths_cv, paths_fin
 
 
def ensemble(probs_list, policy):
    """Combinação de uma lista de matrizes (n_amostras x n_classes)."""
    P = np.stack(probs_list)  # é uma tupla no formato (n_modelos, n_amostras, n_classes)
 
    if policy == "media":
        return P.mean(0).argmax(1)
    if policy == "produto":
        return np.log(P + 1e-12).sum(0).argmax(1)
    if policy == "maximo":
        return P.max(0).argmax(1)
    if policy == "voto":
        votos = P.argmax(2)  # tupla no formato (n_modelos, n_amostras)
        n_classes = P.shape[2]
        contagem = np.apply_along_axis(np.bincount, 0, votos, minlength=n_classes)
        return contagem.argmax(0)
 
    raise ValueError(policy)
 
 
ENSEMBLING_POLICIES = ["media", "produto", "maximo", "voto"]
 
 
def main():
    extractors = list_extractors()
 
    if not extractors:
        raise SystemExit(f"Nenhum CSV encontrado em {FEATURES_DIR}")
 
    print("Extratores:", extractors)
 
    _, y_cv_txt, paths_ref = load(extractors[0], CV_DATASETS)
    _, y_fin_txt, paths_fin_ref = load(extractors[0], [FINAL_DATASET])
 
    # sorteia uma vez só quais imagens entram no 10-fold e usa as mesmas em todo extrator
    cv_indices = sample_cv_indices(y_cv_txt)
    y_cv_txt, paths_ref = y_cv_txt[cv_indices], paths_ref[cv_indices]
    print(f"10-fold com {len(cv_indices)} imagens | conjunto final com {len(y_fin_txt)} imagens")
    le = LabelEncoder().fit(y_cv_txt)
    classes = list(le.classes_)
    y_cv, y_fin = le.transform(y_cv_txt), le.transform(y_fin_txt)
 
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(np.zeros(len(y_cv)), y_cv))
 
    # rodando os classificadores individualmente
    results_map = {}  # mapa na forma (extrator, modelo) -> (probabilidade_da_parte_fora_do_treino_no_fold, probabilidade_final)
    rows = []
    for extractor in extractors:
        print(f"\n=== {extractor} ===")
        probs, paths_cv, paths_fin = individually_train(extractor, cv, le, cv_indices)
 
        # garante que todos os extratores tenham as mesmas imagens na mesma ordem
        assert (paths_cv == paths_ref).all() and (paths_fin == paths_fin_ref).all(), \
            f"{extractor}: imagens diferentes das do extrator {extractors[0]}"
 
        for nome, (out_of_fold, final) in probs.items():
            results_map[(extractor, nome)] = (out_of_fold, final)
            acc_m, acc_s, f1_m, f1_s = metrics_per_fold(y_cv, out_of_fold.argmax(1), folds)
            acc_f, f1_f = final_metrics(y_fin, final.argmax(1))
            rows.append([extractor, nome, acc_m, acc_s, f1_m, f1_s, acc_f, f1_f])
 
    colunas = ["extrator", "modelo", "cv_acc", "cv_acc_std", "cv_f1", "cv_f1_std", "final_acc", "final_f1"]
    ind = pd.DataFrame(rows, columns=colunas).sort_values("cv_acc", ascending=False)
 
    RESULTS_DIR.mkdir(exist_ok=True)
    ind.round(2).to_csv(RESULTS_DIR / "individuais.csv", index=False)
 
    # fazendo a combinação (ensemble)
    # a escolha do top-k usa SÓ a acurácia do 10-fold, nunca o conjunto final
    ranking = list(zip(ind["extrator"], ind["modelo"]))
    groups = {f"todos_{ext}": [k for k in results_map if k[0] == ext] for ext in extractors}
    groups["todos_extratores"] = list(results_map)
    for k in (5, 10, 22):
        if k < len(ranking):
            groups[f"top{k}"] = ranking[:k]
 
    rows = []
    for group_name, members in groups.items():
        for policy in ENSEMBLING_POLICIES:
            pred_cv = ensemble([results_map[m][0] for m in members], policy)
            pred_fin = ensemble([results_map[m][1] for m in members], policy)
            acc_m, acc_s, f1_m, f1_s = metrics_per_fold(y_cv, pred_cv, folds)
            acc_f, f1_f = final_metrics(y_fin, pred_fin)
            rows.append([group_name, len(members), policy, acc_m, acc_s, f1_m, f1_s,
                           acc_f, f1_f])
 
    ens = pd.DataFrame(rows, columns=["grupo", "n_modelos", "regra"] + colunas[2:])
    ens = ens.sort_values("cv_acc", ascending=False)
    ens.round(2).to_csv(RESULTS_DIR / "ensembles.csv", index=False)
 
    # matriz de confusão do melhor individual e do melhor ensemble
    best_alone = ind.iloc[0]
    out_of_fold, final = results_map[(best_alone["extrator"], best_alone["modelo"])]
    label = f"{best_alone['extrator']} + {best_alone['modelo']}"
    plot_matrix(y_cv, out_of_fold.argmax(1), classes, f"{label} (10-fold)",
                  RESULTS_DIR / "matrizes" / "melhor_individual_cv.png")
    plot_matrix(y_fin, final.argmax(1), classes, f"{label} ({FINAL_DATASET})",
                  RESULTS_DIR / "matrizes" / "melhor_individual_final.png")
 
    best_ensemble = ens.iloc[0]
    members = groups[best_ensemble["grupo"]]
    label = f"Ensemble {best_ensemble['grupo']} ({best_ensemble['regra']})"
    plot_matrix(y_cv, ensemble([results_map[m][0] for m in members], best_ensemble["regra"]),
                  classes, f"{label} - 10-fold",
                  RESULTS_DIR / "matrizes" / "melhor_ensemble_cv.png")
    plot_matrix(y_fin, ensemble([results_map[m][1] for m in members], best_ensemble["regra"]),
                  classes, f"{label} - {FINAL_DATASET}",
                  RESULTS_DIR / "matrizes" / "melhor_ensemble_final.png")
 
    pd.set_option("display.width", 200)
    print("\n=== Top 10 individuais ===")
    print(ind.head(10).round(2).to_string(index=False))
    print("\n=== Ensembles ===")
    print(ens.round(2).to_string(index=False))
    print(f"\nResultados salvos em {RESULTS_DIR}")
 
 
if __name__ == "__main__":
    main()
