import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sea
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


def carregaDados(nomeDoarquivo):
    dados = None
    try:
        dados = pd.read_csv(nomeDoarquivo, sep=",")
        return dados
    except FileNotFoundError:
        print(f"Erro: Arquivo '{nomeDoarquivo}' não encontrado.")
    except pd.errors.EmptyDataError:
        print("Erro: Arquivo CSV vazio.")
    except Exception as e:
        print(f"Erro inesperado ao carregar os dados: {e}")
    return None


def preparaDados(dados):
    print(dados.info())
    print(dados.head())
    print(dados.tail())
    print(dados.describe())

    duplicados = dados.duplicated().sum()
    print(f"\nLinhas Duplicadas: {duplicados}")

    print("\nValores Faltantes:")
    missing_values = dados.isnull().sum()
    if missing_values.sum() == 0:
        print("Nenhum valor não preenchido no dataset")
    else:
        print(missing_values[missing_values > 0])
    return dados


def exibirBoxplotsGeral(dados):
    plt.figure(figsize=(15, 8))
    dados.boxplot(rot=90)
    plt.title("Boxplot de Todas as Variáveis Numéricas (Visão Geral)")
    plt.xticks(rotation=45)
    plt.show()


def detectar_outliers(dados):
    """
    Detecta outliers em todas as colunas numéricas de um DataFrame usando o método do IQR.
    Retorna um dicionário com os outliers encontrados por coluna.
    """
    outliers_dict = {}
    num_cols = dados.select_dtypes(include=['int64', 'float64']).columns

    for col in num_cols:
        Q1 = dados[col].quantile(0.25)
        Q3 = dados[col].quantile(0.75)
        IQR = Q3 - Q1
        limite_inferior = Q1 - 1.5 * IQR
        limite_superior = Q3 + 1.5 * IQR

        outliers = dados[(dados[col] < limite_inferior) | (dados[col] > limite_superior)][col]

        if not outliers.empty:
            outliers_dict[col] = {
                "qtd_outliers": len(outliers),
                "valores": outliers.values
            }

    return outliers_dict


def salvar_csv(df, nome_arquivo):
    try:
        df.to_csv(nome_arquivo, index=False)
        print(f"✅ Arquivo '{nome_arquivo}' salvo com sucesso!")
    except PermissionError:
        print(f"❌ Erro: Permissão negada ao tentar salvar '{nome_arquivo}'.")
    except FileNotFoundError:
        print(f"❌ Erro: Caminho não encontrado para salvar '{nome_arquivo}'.")
    except Exception as e:
        print(f"❌ Erro inesperado ao salvar '{nome_arquivo}': {e}")


# MAIN

NOMEARQUIVO = "StressLevelDataset.csv"
dados = carregaDados(NOMEARQUIVO)

if dados is not None:
    dados.drop(columns=["study_load", "living_conditions", "noise_level"], inplace=True)
    preparaDados(dados)

    # Outliers
    outliers_encontrados = detectar_outliers(dados)
    for coluna, info in outliers_encontrados.items():
        print(f"\n📌 Coluna: {coluna}")
        print(f"Quantidade de outliers: {info['qtd_outliers']}")
        print(f"Valores: {info['valores'][:10]} ...")

    # Boxplot e Correlação
    exibirBoxplotsGeral(dados)
    matrizCorrelacao = dados.corr()
    plt.figure(figsize=(16, 14))
    mask = np.triu(np.ones_like(matrizCorrelacao, dtype=bool))
    sea.heatmap(matrizCorrelacao, mask=mask, annot=True, fmt='.2f',
                cmap='YlGnBu', center=0, square=True, linewidths=1,
                cbar_kws={"shrink": .8})
    plt.title('Matriz de Correlação', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.show()

    # Correlação com Target
    correlacao_stress = matrizCorrelacao['stress_level'].drop('stress_level')
    top_corr = correlacao_stress.abs().sort_values(ascending=False).head(10)
    plt.figure(figsize=(10, 6))
    sea.barplot(x=top_corr.values, y=top_corr.index, palette="viridis")
    plt.title("Top 10 Features mais Correlacionadas (em valor absoluto) com Stress Level")
    plt.xlabel("Correlação absoluta")
    plt.ylabel("Variáveis")
    plt.show()

    #  Estratificação manual 
    dados_treino = pd.DataFrame()
    dados_teste = pd.DataFrame()
    for classe, grupo in dados.groupby('stress_level'):
        grupo_embaralhado = grupo.sample(frac=1, random_state=42)
        tamanho_treino = int(0.7 * len(grupo_embaralhado))
        dados_treino = pd.concat([dados_treino, grupo_embaralhado[:tamanho_treino]])
        dados_teste = pd.concat([dados_teste, grupo_embaralhado[tamanho_treino:]])

    dados_treino = dados_treino.sample(frac=1, random_state=42).reset_index(drop=True)
    dados_teste = dados_teste.sample(frac=1, random_state=42).reset_index(drop=True)

    salvar_csv(dados_treino, "dados_treino.csv")
    salvar_csv(dados_teste, "dados_teste.csv")

    X_treino = dados_treino.drop(columns=['stress_level'])
    y_treino = dados_treino['stress_level']
    X_teste = dados_teste.drop(columns=['stress_level'])
    y_teste = dados_teste['stress_level']

    # Modelo
    modelo = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    modelo.fit(X_treino, y_treino)
    y_pred = modelo.predict(X_teste)

    print("\n📊 Relatório de Classificação:")
    print(classification_report(y_teste, y_pred))

    print("\n📉 Matriz de Confusão:")
    matriz = confusion_matrix(y_teste, y_pred)
    sea.heatmap(matriz, annot=True, fmt='d', cmap='Blues')
    plt.title("Matriz de Confusão - Previsão de Stress Level")
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.show()

    # Importância das variáveis
    importancias = pd.Series(modelo.feature_importances_, index=X_treino.columns)
    importancias.sort_values(ascending=True).plot(kind='barh', figsize=(10,6), color='teal')
    plt.title("Importância das Variáveis no Modelo")
    plt.xlabel("Importância")
    plt.ylabel("Feature")
    plt.show()