"""Prevê o déficit verde só com variáveis socioeconômicas e de infraestrutura."""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import DMatrix, XGBClassifier

from deficit_verde.dados import carregar

SEMENTE = 42

# Arborização, LST e NDBI ficam fora: definem ou acompanham o alvo.
VARIAVEIS = [
    "renda_media_responsavel",
    "renda_por_morador",
    "n_moradores",
    "pct_pavimentacao",
    "pct_calcada",
    "pct_iluminacao",
    "indice_precariedade",
]

# Encontrados pelo Optuna na versão original do trabalho (50 tentativas, sem semente).
PARAMETROS_XGB = {
    "n_estimators": 354,
    "max_depth": 10,
    "learning_rate": 0.054358255859832845,
    "scale_pos_weight": 1.1638350611032897,
    "gamma": 0.4613489004194978,
}


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Cria as variáveis derivadas e descarta setores sem dado de domicílio ou renda."""
    df = df.copy()
    df["renda_por_morador"] = df["renda_media_responsavel"] * df["n_responsaveis"] / df["n_moradores"]
    df["indice_precariedade"] = (1 - df["pct_pavimentacao"]) + (1 - df["pct_calcada"]) + df["pct_sem_bueiro"]
    return df.dropna(subset=VARIAVEIS).reset_index(drop=True)


def criar_modelos() -> dict:
    """O SMOTE dentro do pipeline só vê a parte de treino de cada divisão."""
    estimadores = {
        "Regressão logística": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=SEMENTE),
        "SVM (RBF)": SVC(),
        "XGBoost": XGBClassifier(**PARAMETROS_XGB, n_jobs=2, random_state=SEMENTE),
    }
    return {
        nome: make_pipeline(StandardScaler(), SMOTE(random_state=SEMENTE), estimador)
        for nome, estimador in estimadores.items()
    }


def metodo_escore(modelo) -> str:
    return "predict_proba" if hasattr(modelo, "predict_proba") else "decision_function"


def pontuar(modelo, X) -> np.ndarray:
    escore = getattr(modelo, metodo_escore(modelo))(X)
    return escore[:, 1] if escore.ndim == 2 else escore


def melhor_limiar(y, escore) -> float:
    """Limiar de maior F1 da classe com déficit."""
    precisao, recall, limiares = precision_recall_curve(y, escore)
    f1 = 2 * precisao * recall / np.maximum(precisao + recall, 1e-12)
    return float(limiares[np.argmax(f1[:-1])])


def avaliar(modelo, X_treino, y_treino, X_teste, y_teste) -> dict[str, float]:
    """Escolhe o limiar com validação cruzada no treino e mede uma vez no teste."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMENTE)
    fora = cross_val_predict(modelo, X_treino, y_treino, cv=cv, method=metodo_escore(modelo))
    limiar = melhor_limiar(y_treino, fora[:, 1] if fora.ndim == 2 else fora)
    modelo.fit(X_treino, y_treino)
    escore = pontuar(modelo, X_teste)
    previsto = escore >= limiar
    return {
        "AUC": roc_auc_score(y_teste, escore),
        "PR-AUC": average_precision_score(y_teste, escore),
        "Recall": recall_score(y_teste, previsto),
        "Precisão": precision_score(y_teste, previsto, zero_division=0),
        "F1-macro": f1_score(y_teste, previsto, average="macro"),
        "Acurácia": float(np.mean(previsto == y_teste)),
    }


def auc_por_regiao(modelo, X, y, regiao) -> float:
    """AUC quando o modelo é testado em subdistritos que não viu no treino."""
    escores = np.empty(len(y))
    for treino, teste in StratifiedGroupKFold(5, shuffle=True, random_state=SEMENTE).split(X, y, regiao):
        modelo.fit(X.iloc[treino], y.iloc[treino])
        escores[teste] = pontuar(modelo, X.iloc[teste])
    return roc_auc_score(y, escores)


def importancia_shap(modelo_xgb, X) -> pd.Series:
    """Média do valor SHAP absoluto por variável, calculada pelo próprio XGBoost."""
    padronizado = modelo_xgb[0].transform(X)
    contribuicoes = modelo_xgb[-1].get_booster().predict(DMatrix(padronizado), pred_contribs=True)
    return pd.Series(np.abs(contribuicoes[:, :-1]).mean(axis=0), index=X.columns).sort_values(ascending=False)


def main() -> None:
    df = preparar(carregar())
    X, y = df[VARIAVEIS], df["deficit_verde"]
    X_treino, X_teste, y_treino, y_teste = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEMENTE)
    print(f"{len(df)} setores, {y.mean():.1%} com déficit verde. Teste: {len(y_teste)}\n")

    modelos = criar_modelos()
    resultados = pd.DataFrame(
        {nome: avaliar(m, X_treino, y_treino, X_teste, y_teste) for nome, m in modelos.items()}
    ).T
    print(resultados.round(3).to_string())

    print("\nImportância no XGBoost (SHAP médio absoluto)")
    print(importancia_shap(modelos["XGBoost"], X_teste).round(3).to_string())

    # Posições 7 a 10 do código do setor: distrito e subdistrito.
    regiao = df["CD_setor"].str[7:11]
    print(f"\nAUC do XGBoost em subdistritos fora do treino: "
          f"{auc_por_regiao(modelos['XGBoost'], X, y, regiao):.3f}")


if __name__ == "__main__":
    main()
