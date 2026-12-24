"""Baixa os agregados do Censo 2022, junta com os dados de satélite e grava data/setores_bh.csv."""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
CSV_SATELITE = DATA / "gee_lst_ndbi_mapbiomas.csv"
CSV_SETORES = DATA / "setores_bh.csv"
COD_BH = "3106200"

_CENSO = "https://ftp.ibge.gov.br/Censos/Censo_Demografico_2022/"
_ENTORNO = (
    _CENSO + "Agregados_por_Setores_Censitarios_Caracteristicas_urbanisticas_do_entorno_dos_domicilios/"
    "Agregados_por_Setor_csv/Agregados_por_setores_entorno_"
)
FONTES = {
    "dom": _ENTORNO + "domic%C3%ADlios_BR.zip",
    "faces": _ENTORNO + "faces_BR.zip",
    "renda": _CENSO + "Agregados_por_Setores_Censitarios_Rendimento_do_Responsavel/"
    "Agregados_por_setores_renda_responsavel_BR_20260508_csv.zip",
}

FLORESTA_MAPBIOMAS = [3, 4, 5]  # formação florestal, savânica e mangue


def baixar(nome: str) -> Path:
    destino = DATA / "bruto" / f"{nome}.zip"
    if destino.exists():
        return destino
    destino.parent.mkdir(parents=True, exist_ok=True)
    print(f"Baixando {FONTES[nome]}")
    resposta = requests.get(FONTES[nome], timeout=300)
    resposta.raise_for_status()
    # Grava com outro nome antes, para um download interrompido não parecer completo.
    parcial = destino.with_suffix(".parcial")
    parcial.write_bytes(resposta.content)
    if not zipfile.is_zipfile(parcial):
        raise ValueError(f"O IBGE não devolveu um ZIP em {FONTES[nome]}")
    return parcial.rename(destino)


def ler_bh(caminho: Path, coluna_setor: str, colunas: dict[str, str]) -> pd.DataFrame:
    """Lê do ZIP só os setores de BH. O IBGE marca com X os valores omitidos por sigilo."""
    with zipfile.ZipFile(caminho) as z:
        csv = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(csv) as f:
            df = pd.read_csv(f, sep=";", encoding="latin-1", dtype=str)
    df.columns = df.columns.str.strip()
    df = df[df[coluna_setor].str.startswith(COD_BH)].rename(columns={coluna_setor: "CD_setor", **colunas})
    df = df[["CD_setor", *colunas.values()]]
    df[list(colunas.values())] = df[list(colunas.values())].apply(pd.to_numeric, errors="coerce")
    return df


def indicadores_domicilios(dom: pd.DataFrame) -> pd.DataFrame:
    total = dom["domicilios"].replace(0, np.nan)
    return pd.DataFrame({
        "CD_setor": dom["CD_setor"],
        "pct_pavimentacao": dom["pavimentada"] / total,
        "pct_sem_bueiro": dom["sem_bueiro"] / total,
        "pct_iluminacao": dom["iluminada"] / total,
        "pct_calcada": dom["calcada"] / total,
    })


def indice_arborizacao(faces: pd.DataFrame) -> pd.DataFrame:
    """0 = nenhuma face de quadra com árvore; 1 = todas com cinco ou mais."""
    total = faces["faces"].replace(0, np.nan)
    pontos = faces["arv_1_2"] + 2 * faces["arv_3_4"] + 3 * faces["arv_5"]
    return pd.DataFrame({"CD_setor": faces["CD_setor"], "indice_arborizacao": pontos / (3 * total)})


def marcar_deficit(df: pd.DataFrame) -> pd.Series:
    """Setor entre os 25% mais quentes, com arborização até a mediana e centro fora de mata."""
    return (
        (df["LST"] >= df["LST"].quantile(0.75))
        & (df["indice_arborizacao"] <= df["indice_arborizacao"].median())
        & ~df["classification_2022"].isin(FLORESTA_MAPBIOMAS)
    ).astype(int)


def montar() -> pd.DataFrame:
    dom = ler_bh(baixar("dom"), "CD_setor", {
        "V05000": "domicilios", "V05006": "pavimentada", "V05010": "sem_bueiro",
        "V05012": "iluminada", "V05021": "calcada",
    })
    faces = ler_bh(baixar("faces"), "COD_SETOR_M22FINAL", {
        "V05400": "faces", "V05431": "arv_1_2", "V05432": "arv_3_4", "V05433": "arv_5",
    })
    renda = ler_bh(baixar("renda"), "CD_SETOR", {
        "V06001": "n_responsaveis", "V06002": "n_moradores", "V06004": "renda_media_responsavel",
    })
    satelite = pd.read_csv(CSV_SATELITE, dtype={"CD_setor": str})
    df = (
        indicadores_domicilios(dom)
        .merge(indice_arborizacao(faces), on="CD_setor", validate="1:1")
        .merge(renda, on="CD_setor", how="left", validate="1:1")
        .merge(satelite, on="CD_setor", how="left", validate="1:1")
    )
    df["deficit_verde"] = marcar_deficit(df)
    return df


def carregar() -> pd.DataFrame:
    if not CSV_SETORES.exists():
        raise SystemExit("Falta data/setores_bh.csv. Rode antes: python -m deficit_verde.dados")
    return pd.read_csv(CSV_SETORES, dtype={"CD_setor": str})


if __name__ == "__main__":
    setores = montar()
    setores.to_csv(CSV_SETORES, index=False)
    print(f"{len(setores)} setores, {setores['deficit_verde'].sum()} com déficit verde. Gravado em {CSV_SETORES}")
