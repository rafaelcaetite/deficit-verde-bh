"""Repete o cálculo do artigo da disciplina, com os erros de avaliação que ele tinha.

O limiar do XGBoost era escolhido no próprio teste, e a AUC era calculada sobre
os rótulos previstos, não sobre as probabilidades. Serve só para comparação.
"""

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from deficit_verde.dados import carregar
from deficit_verde.modelo import PARAMETROS_XGB, SEMENTE, melhor_limiar


def main() -> None:
    df = carregar()
    df = df.fillna(df.median(numeric_only=True))
    X = pd.DataFrame({
        "renda_media_responsavel": df["renda_media_responsavel"],
        "renda_per_capita": df["renda_media_responsavel"] / (df["n_moradores"] + 1e-5),
        "n_moradores": df["n_moradores"],
        "pct_pavimentacao": df["pct_pavimentacao"],
        "indice_precariedade": 200 - df["pct_pavimentacao"] - df["pct_calcada"] + df["pct_sem_bueiro"],
        "pct_calcada": df["pct_calcada"],
        "pct_iluminacao": df["pct_iluminacao"],
    })
    y = df["deficit_verde"]
    X_treino, X_teste, y_treino, y_teste = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEMENTE)
    escala = StandardScaler().fit(X_treino)
    X_bal, y_bal = SMOTE(random_state=SEMENTE).fit_resample(escala.transform(X_treino), y_treino)
    modelo = XGBClassifier(**PARAMETROS_XGB, n_jobs=2, random_state=SEMENTE).fit(X_bal, y_bal)

    prob = modelo.predict_proba(escala.transform(X_teste))[:, 1]
    limiar = melhor_limiar(y_teste, prob)
    previsto = prob >= limiar
    print(f"Limiar escolhido no teste: {limiar:.4f} (artigo: 0,2067)")
    print(f"AUC sobre os rótulos:      {roc_auc_score(y_teste, previsto):.3f} (artigo: 0,660)")
    print(f"Recall:                    {recall_score(y_teste, previsto):.3f} (artigo: 0,886)")
    print(f"Acurácia:                  {accuracy_score(y_teste, previsto):.3f} (artigo: 0,500)")
    print(f"Recall com o limiar 0,2067: {recall_score(y_teste, prob >= 0.2067):.3f}")


if __name__ == "__main__":
    main()
