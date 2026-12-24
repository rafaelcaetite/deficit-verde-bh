"""Regera data/gee_lst_ndbi_mapbiomas.csv no Google Earth Engine.

Opcional: o CSV já está no repositório. Precisa de conta no Earth Engine e de
pip install earthengine-api geemap
"""

import os

import ee
import geemap
import geobr
import pandas as pd

from deficit_verde.dados import COD_BH, CSV_SATELITE

MAPBIOMAS = "projects/mapbiomas-public/assets/brazil/lulc/collection9/mapbiomas_collection90_integration_v1"


def lst_e_ndbi(imagem):
    """Fatores de escala da Coleção 2 Nível 2 do Landsat; LST convertida de kelvin para °C."""
    lst = imagem.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("LST")
    return imagem.addBands([lst, imagem.normalizedDifference(["SR_B6", "SR_B5"]).rename("NDBI")])


def extrair(projeto: str) -> pd.DataFrame:
    ee.Initialize(project=projeto)
    malha = geobr.read_census_tract(code_tract=int(COD_BH), year=2022)
    malha["CD_setor"] = malha["code_tract"].astype(str)
    malha["geometry"] = malha.to_crs("EPSG:3857").centroid.to_crs("EPSG:4326")
    pontos = geemap.geopandas_to_ee(malha[["CD_setor", "geometry"]])

    landsat = (
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
        .filterBounds(pontos.geometry().bounds())
        .filterDate("2022-01-01", "2022-12-31")
        .map(lst_e_ndbi)
        .select(["LST", "NDBI"])
        .median()
    )
    imagem = ee.Image(MAPBIOMAS).select("classification_2022").addBands(landsat)
    df = geemap.ee_to_df(imagem.reduceRegions(collection=pontos, reducer=ee.Reducer.first(), scale=30))
    # O Earth Engine devolve o código do setor como número: 310620005620001.0
    df["CD_setor"] = df["CD_setor"].astype(str).str.replace(r"\.0$", "", regex=True)
    return df[["CD_setor", "classification_2022", "LST", "NDBI"]].dropna(subset=["LST", "NDBI"])


if __name__ == "__main__":
    projeto_gee = os.environ.get("GEE_PROJECT")
    if not projeto_gee:
        raise SystemExit("Defina GEE_PROJECT com o ID do seu projeto no Google Cloud e rode: earthengine authenticate")
    extrair(projeto_gee).to_csv(CSV_SATELITE, index=False)
