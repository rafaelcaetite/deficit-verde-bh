import zipfile

import numpy as np
import pandas as pd
import pytest

from deficit_verde import dados


def test_ler_bh_filtra_municipio_e_trata_sigilo(tmp_path):
    caminho = tmp_path / "x.zip"
    with zipfile.ZipFile(caminho, "w") as z:
        z.writestr("x.csv", "CD_SETOR;V06004\n310620005620001;2453.03\n310620005620002;X\n355030800000001;9\n")
    df = dados.ler_bh(caminho, "CD_SETOR", {"V06004": "renda"})
    assert df["CD_setor"].tolist() == ["310620005620001", "310620005620002"]
    assert df["renda"].iloc[0] == 2453.03
    assert np.isnan(df["renda"].iloc[1])


def test_indice_arborizacao_vai_de_zero_a_um():
    faces = pd.DataFrame({
        "CD_setor": list("abcd"), "faces": [10, 10, 10, 0],
        "arv_1_2": [0, 0, 10, 0], "arv_3_4": 0, "arv_5": [0, 10, 0, 0],
    })
    indice = dados.indice_arborizacao(faces)["indice_arborizacao"]
    assert indice[:3].tolist() == pytest.approx([0, 1, 1 / 3])
    assert np.isnan(indice[3])


def test_deficit_exige_calor_pouca_arvore_e_centro_fora_de_mata():
    df = pd.DataFrame({
        "LST": [20, 21, 22, 30, 30, 30, 23, 24, 20, 21, 20, 20],
        "indice_arborizacao": [0.9, 0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1, 0.1, 0.9, 0.1],
        "classification_2022": [24, 24, 24, 24, 3, 24, 24, 24, 24, 24, 24, 24],
    })
    assert dados.marcar_deficit(df).tolist() == [0, 0, 0, 1] + [0] * 8


def test_resposta_que_nao_e_zip_nao_fica_em_cache(tmp_path, monkeypatch):
    class Resposta:
        content = b"<html>manutencao</html>"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(dados, "DATA", tmp_path)
    monkeypatch.setattr(dados.requests, "get", lambda *a, **k: Resposta())
    with pytest.raises(ValueError, match="ZIP"):
        dados.baixar("renda")
    assert not (tmp_path / "bruto" / "renda.zip").exists()
