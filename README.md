#  Predição de Níveis de Estresse (Eustress, Distress, No Stress)


Este projeto é acadêmico e tem como objetivo desenvolver um modelo de Machine Learning capaz de **prever o nível de estresse de uma pessoa** com base em variáveis numéricas obtidas em um dataset de análise de comportamento e fatores ambientais.

---

##  Objetivo

O modelo classifica o nível de estresse de cada pessoa em três categorias:

- **Eustress:** Estresse positivo (motivador)
- **Distress:** Estresse negativo (prejudicial)
- **No Stress:** Ausência de estresse

---

## Tecnologias Utilizadas

| Categoria | Ferramenta |
|------------|-------------|
| Linguagem | Python 3.10+ |
| Bibliotecas | pandas, numpy, matplotlib, seaborn, scikit-learn |
| Modelo | RandomForestClassifier |
| Ambiente | VSCode |

---

## Pipeline do Projeto

### 1️ Carregamento e Análise dos Dados
- Verificação de valores ausentes e duplicados  
- Detecção e exclusão de **outliers** nas variáveis `study_load`, `living_conditions` e `noise_level`  
- Exibição de **boxplots gerais** e **matriz de correlação**

### 2️ Divisão dos Dados
- Implementação de **divisão manual em Pandas puro**, mantendo **estratificação por classe** (`stress_level`)
- Separação:
  - 70% → Treino  
  - 30% → Teste  

### 3️ Modelagem
- Modelo: **Random Forest Classifier**
- Parâmetros principais:
  ```python
  RandomForestClassifier(
      n_estimators=100,
      random_state=42,
      n_jobs=-1
  )



### Link do Dataset no Kaggle
https://www.kaggle.com/datasets/mdsultanulislamovi/student-stress-monitoring-datasets
