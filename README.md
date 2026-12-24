# Déficit verde em Belo Horizonte

Cruza renda, arborização e temperatura dos 5.116 setores censitários de Belo Horizonte para medir se os bairros mais pobres têm menos verde.

Começou como projeto final individual da disciplina de Inteligência Artificial na UFV, em 2026. Esta versão troca o notebook original por módulos Python e corrige a avaliação do modelo.

## O que os dados mostram

![Arborização, temperatura e déficit verde por quartil de renda](figuras/renda.png)

- Quanto maior a renda do setor, mais árvores nas ruas (Spearman de 0,73). O índice médio vai de 0,22 no quartil mais pobre a 0,79 no mais rico.
- A temperatura quase não acompanha a renda (-0,17). O quartil mais rico é o mais fresco, mas o mais pobre vem logo depois.
- Por isso o déficit verde, que exige calor e pouca árvore ao mesmo tempo, é raro só no quartil mais rico: 2,3% dos setores, contra 16% a 23% nos outros três.
- A arborização é concentrada no espaço (I de Moran de 0,67, p = 0,001).

![Mapa dos agrupamentos de arborização](figuras/mapa_arborizacao.png)

### Dá para prever o déficit sem olhar para árvore nem temperatura?

Pouco. Usando só renda, população e infraestrutura, em 1.021 setores de teste:

| Modelo | AUC | PR-AUC | Recall | Precisão |
|---|---:|---:|---:|---:|
| Regressão logística | 0,670 | 0,212 | 0,866 | 0,206 |
| Random Forest | 0,683 | 0,233 | 0,772 | 0,214 |
| SVM (RBF) | 0,699 | 0,239 | 0,839 | 0,204 |
| XGBoost | 0,700 | 0,246 | 0,812 | 0,220 |

O déficit ocorre em 14,6% dos setores, então uma precisão de 22% é só um pouco melhor que o acaso. Em subdistritos que não aparecem no treino, a AUC do XGBoost cai para 0,665. O modelo serve para mostrar que renda e infraestrutura carregam algum sinal, e não para escolher onde plantar.

### Diferenças em relação ao artigo da disciplina

O artigo relatava AUC de 0,66 e recall de 88,5% para o XGBoost. `python -m deficit_verde.reproduzir_artigo` repete aquela conta com os mesmos hiperparâmetros:

- A AUC se repete (0,659), mas era calculada sobre os rótulos previstos, e não sobre as probabilidades.
- O recall não se repete: deu 80,5%. O limiar era escolhido no próprio conjunto de teste, e por isso muda com pequenas diferenças do modelo. As versões das bibliotecas usadas na época não foram registradas.
- O artigo atribuía a arborização ao MapBiomas. Ela vem da pesquisa de entorno do Censo; do MapBiomas sai só a classe de cobertura do solo.
- O artigo descrevia o déficit pelos piores tercis de arborização, NDBI e temperatura. O código sempre usou a definição abaixo, que não inclui o NDBI.
- A "renda per capita" dividia a renda média pela população do setor. Agora é a renda total dos responsáveis dividida pelos moradores.

## Rodar

Precisa de Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m deficit_verde.dados     # baixa cerca de 30 MB do IBGE e monta data/setores_bh.csv
python -m deficit_verde.modelo    # tabela de métricas, cerca de um minuto
python -m deficit_verde.figuras   # correlações e figuras; baixa a malha do geobr (381 MB)
```

Testes:

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

## Dados

| Fonte | O que entra | Onde fica |
|---|---|---|
| IBGE, Censo 2022, entorno dos domicílios | árvores, calçada, pavimentação, iluminação, bueiro | baixado para `data/bruto/` |
| IBGE, Censo 2022, renda do responsável | renda média, responsáveis, moradores | baixado para `data/bruto/` |
| Landsat 9 (USGS), mediana de 2022 | temperatura da superfície e NDBI | `data/gee_lst_ndbi_mapbiomas.csv` |
| MapBiomas, Coleção 9 | classe de cobertura do solo em 2022 | `data/gee_lst_ndbi_mapbiomas.csv` |

O CSV de satélite está no repositório porque gerá-lo exige conta no Google Earth Engine. Para refazer: `python -m deficit_verde.extrair_satelite`. Esse script foi reorganizado e ainda não foi executado de novo.

Um setor tem déficit verde quando está entre os 25% mais quentes, tem arborização até a mediana da cidade e seu centro não cai em mata.

## Decisões

- Arborização, temperatura e NDBI não entram no modelo, porque definem o alvo ou andam junto com ele.
- O SMOTE e a padronização ficam dentro do pipeline e só veem o treino de cada divisão.
- O limiar de decisão sai de validação cruzada no treino. O teste é usado uma vez.
- Os hiperparâmetros do XGBoost vieram da busca com Optuna feita no trabalho original.

## Limitações

- Temperatura e cobertura do solo são lidas no pixel do centro do setor, e não na média da área. Em setores grandes isso representa mal o conjunto.
- As imagens do Landsat não passaram por máscara de nuvens. A mediana do ano reduz o problema, mas não elimina.
- O índice de arborização conta árvores nas ruas. Parques e quintais ficam de fora.
- Treze setores sem dado de renda ou domicílio foram descartados do modelo.
- São correlações de um único ano. Nada aqui prova causa.

## Licença

O código está sob a [licença MIT](LICENSE). Ela não cobre os dados: os do IBGE, do MapBiomas e do Landsat (USGS), inclusive o CSV derivado em `data/`, seguem as licenças e os termos de cada fonte.
