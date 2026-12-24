import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from deficit_verde import modelo


def setores(n=300):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "renda_media_responsavel": rng.uniform(1000, 20000, n),
        "n_responsaveis": rng.integers(50, 300, n),
        "n_moradores": rng.integers(300, 900, n),
        "pct_pavimentacao": rng.uniform(0, 1, n),
        "pct_calcada": rng.uniform(0, 1, n),
        "pct_iluminacao": rng.uniform(0, 1, n),
        "pct_sem_bueiro": rng.uniform(0, 1, n),
    })
    df["deficit_verde"] = (df["renda_media_responsavel"] < 4000).astype(int)
    return df


def test_variaveis_que_definem_o_alvo_ficam_fora():
    assert not {"LST", "NDBI", "indice_arborizacao", "classification_2022"} & set(modelo.VARIAVEIS)


def test_preparar_calcula_renda_por_morador_e_descarta_faltantes():
    df = setores(3)
    df.loc[0, ["renda_media_responsavel", "n_responsaveis", "n_moradores"]] = [3000, 100, 250]
    df.loc[1, "renda_media_responsavel"] = np.nan
    pronto = modelo.preparar(df)
    assert len(pronto) == 2
    assert pronto.loc[0, "renda_por_morador"] == pytest.approx(1200)


def test_melhor_limiar_separa_classes():
    assert modelo.melhor_limiar([0, 0, 1, 1], np.array([0.1, 0.2, 0.7, 0.9])) == 0.7


def test_limiar_nao_depende_dos_rotulos_de_teste(monkeypatch):
    vistos = []
    original = modelo.melhor_limiar
    monkeypatch.setattr(modelo, "melhor_limiar", lambda y, e: vistos.append(len(y)) or original(y, e))
    df = modelo.preparar(setores())
    X, y = df[modelo.VARIAVEIS], df["deficit_verde"]
    resultado = modelo.avaliar(LogisticRegression(max_iter=5000), X[:200], y[:200], X[200:], y[200:])
    assert vistos == [200]
    assert resultado["AUC"] > 0.9
