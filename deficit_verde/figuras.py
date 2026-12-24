"""Correlações, gráfico por faixa de renda e mapa de agrupamentos de arborização."""

import geobr
import matplotlib.pyplot as plt
import pandas as pd
from esda.moran import Moran, Moran_Local
from libpysal.weights import Queen
from matplotlib.patches import Patch

from deficit_verde.dados import COD_BH, DATA, carregar

FIGURAS = DATA.parent / "figuras"
PERMUTACOES = 999
AGRUPAMENTOS = {
    0: ("Sem significância", "#e6e6e6"),
    1: ("Muita árvore, vizinhos com muita", "#1b7837"),
    2: ("Pouca árvore, vizinhos com muita", "#a6dba0"),
    3: ("Pouca árvore, vizinhos com pouca", "#b35806"),
    4: ("Muita árvore, vizinhos com pouca", "#fdb863"),
}


def faixas_de_renda(df: pd.DataFrame) -> pd.DataFrame:
    quartil = pd.qcut(df["renda_media_responsavel"], 4, labels=["1 (menor)", "2", "3", "4 (maior)"])
    return df.groupby(quartil, observed=True)[["indice_arborizacao", "LST", "deficit_verde"]].mean()


def grafico_renda(df: pd.DataFrame) -> None:
    faixas = faixas_de_renda(df)
    fig, eixos = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    paineis = [
        ("indice_arborizacao", "Índice de arborização (0 a 1)", "{:.2f}", 1),
        ("LST", "Temperatura da superfície (°C)", "{:.1f}", 1),
        ("deficit_verde", "Setores com déficit verde (%)", "{:.1f}", 100),
    ]
    for ax, (coluna, titulo, formato, fator) in zip(eixos, paineis, strict=True):
        barras = ax.bar(faixas.index.astype(str), faixas[coluna] * fator, color="#4a7c59", width=0.65)
        ax.bar_label(barras, fmt=formato, padding=2)
        ax.set_title(titulo, fontsize=11)
        ax.set_xlabel("Quartil de renda do setor")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_yticks([])
    fig.savefig(FIGURAS / "renda.png", dpi=150)


def mapa_lisa(df: pd.DataFrame) -> None:
    malha = geobr.read_census_tract(code_tract=int(COD_BH), year=2022)
    malha["CD_setor"] = malha["code_tract"].astype(str).str.replace(r"\.0$", "", regex=True)
    gdf = malha.merge(df, on="CD_setor").dropna(subset=["indice_arborizacao"]).reset_index(drop=True)
    pesos = Queen.from_dataframe(gdf, use_index=False, silence_warnings=True)
    pesos.transform = "r"
    valores = gdf["indice_arborizacao"].to_numpy()

    geral = Moran(valores, pesos, permutations=PERMUTACOES)
    print(f"\nI de Moran da arborização: {geral.I:.3f} (p = {geral.p_sim:.3f}, {len(gdf)} setores)")
    local = Moran_Local(valores, pesos, permutations=PERMUTACOES, seed=42)
    gdf["grupo"] = local.q * (local.p_sim < 0.05)
    print(gdf["grupo"].map(lambda g: AGRUPAMENTOS[g][0]).value_counts().to_string())

    fig, ax = plt.subplots(figsize=(8, 9), layout="constrained")
    gdf.plot(color=gdf["grupo"].map(lambda g: AGRUPAMENTOS[g][1]), ax=ax, edgecolor="none")
    ax.set_axis_off()
    ax.set_title("Agrupamentos de arborização das ruas, Belo Horizonte, 2022")
    ax.legend(handles=[Patch(color=cor, label=nome) for nome, cor in AGRUPAMENTOS.values()],
              loc="lower right", frameon=False)
    fig.savefig(FIGURAS / "mapa_arborizacao.png", dpi=130)


def main() -> None:
    df = carregar()
    FIGURAS.mkdir(exist_ok=True)
    colunas = ["indice_arborizacao", "LST", "NDBI", "deficit_verde"]
    print("Correlação de Spearman com a renda média do responsável")
    print(df[colunas].corrwith(df["renda_media_responsavel"], method="spearman").round(3).to_string())
    print("\nMédias por quartil de renda")
    print(faixas_de_renda(df).round(3).to_string())
    grafico_renda(df)
    mapa_lisa(df)


if __name__ == "__main__":
    main()
