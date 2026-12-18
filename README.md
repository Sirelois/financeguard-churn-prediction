# FinanceGuard: predicción y segmentación de abandono de clientes bancarios

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

Proyecto integrador del **Módulo 4 (Machine Learning)** de la carrera de Data Science de **Henry**.

## El problema de negocio

**FinanceGuard** es un banco que pierde alrededor del **20 % de sus clientes**. Retener a un cliente cuesta mucho menos que conseguir uno nuevo, así que el banco necesita dos cosas:

1. **Anticipar** qué clientes tienen más riesgo de irse (aprendizaje supervisado).
2. **Segmentar** la cartera en perfiles para diseñar acciones de retención específicas (aprendizaje no supervisado).

## Dataset

[Bank Customer Churn (Kaggle)](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling): 10.000 clientes y 10 variables (score crediticio, país, género, edad, antigüedad, saldo, cantidad de productos, tarjeta de crédito, actividad y salario estimado). La variable objetivo es `Exited` (1 = el cliente abandonó el banco).

Las clases están **desbalanceadas**: casi 4 de cada 5 clientes se quedan, y eso condiciona la elección de las métricas.

![Distribución del churn](images/distribucion_churn.png)

## Metodología

| Notebook | Contenido |
|---|---|
| [`1_EDA_RegresionLogistica.ipynb`](Notebooks/1_EDA_RegresionLogistica.ipynb) | Análisis exploratorio, tratamiento de outliers, correlaciones, encoding y escalado. Modelo base: regresión logística con curva ROC y AUC. |
| [`2_GradientBoosting_Optimizacion.ipynb`](Notebooks/2_GradientBoosting_Optimizacion.ipynb) | Random Forest, XGBoost, LightGBM, CatBoost, Stacking y optimización de hiperparámetros con GridSearchCV. |
| [`3_AprendizajeNoSupervisado.ipynb`](Notebooks/3_AprendizajeNoSupervisado.ipynb) | Segmentación con K-Means (método del codo y de la silueta) y DBSCAN; visualización con PCA y t-SNE. |

El informe completo está en [`Documentacion/Reporte de Modelos.pdf`](Documentacion/Reporte%20de%20Modelos.pdf).

## Resultados: modelos supervisados

Como el objetivo es **detectar a los clientes que se van**, la métrica principal es el **recall de la clase 1 (churn)**: un cliente que se va y no se detecta es una pérdida directa.

| Modelo | Accuracy | Recall (churn) | F1 (churn) |
|---|---:|---:|---:|
| Regresión logística (base) | 0.811 | 0.201 | 0.295 |
| Random Forest | 0.866 | 0.468 | 0.578 |
| XGBoost | 0.858 | 0.496 | 0.579 |
| LightGBM | 0.868 | 0.499 | 0.598 |
| CatBoost | 0.866 | 0.496 | 0.592 |
| Stacking | 0.868 | 0.504 | 0.600 |
| **XGBoost optimizado (GridSearchCV)** | **0.871** | **0.527** | **0.615** |

- La regresión logística llega a un AUC de 0.78, pero solo detecta 1 de cada 5 clientes que abandonan: el desbalance la lleva a predecir casi siempre "se queda".
- Los modelos de ensamble **multiplican por 2,6 el recall** (de 0.20 a 0.53) y suben la accuracy de 0.81 a 0.87.
- Mejores hiperparámetros de XGBoost: `learning_rate=0.1`, `max_depth=5`, `n_estimators=200` (8 combinaciones con validación cruzada de 5 folds).

## Resultados: segmentación de clientes

Con el método del codo y el de la silueta se eligió **K = 4** clusters para K-Means.

| Método del codo | Método de la silueta |
|---|---|
| ![Codo](images/metodo_codo.png) | ![Silueta](images/metodo_silueta.png) |

| Cluster | Tasa de churn | Rasgo distintivo |
|---|---:|---|
| 0 | 21 % | Saldo alto y salario estimado alto |
| 1 | 20 % | Saldo alto y salario estimado bajo |
| 2 | **12 %** (el más estable) | Saldo casi nulo y más productos contratados |
| 3 | **43 %** (el más riesgoso) | Clientes de mayor edad |

**Recomendación:** concentrar los esfuerzos de retención en el **cluster 3** (clientes mayores), que abandona más del doble que el promedio.

DBSCAN no logró segmentar bien los datos: con un `eps` alto agrupa todo en un solo cluster y con uno bajo genera demasiado ruido. Por eso se eligió K-Means.

| PCA (31,9 % de varianza explicada) | t-SNE |
|---|---|
| ![PCA](images/clusters_pca.png) | ![t-SNE](images/clusters_tsne.png) |

## Cómo ejecutarlo

```bash
git clone https://github.com/Sirelois/financeguard-churn-prediction.git
cd financeguard-churn-prediction
pip install -r requirements.txt
```

1. Descargá `Churn_Modelling.csv` desde [Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) y guardalo en la carpeta `Notebooks/`.
2. Abrí los notebooks en orden (1, 2 y 3) con Jupyter.

## Estructura

```
├── Notebooks/
│   ├── 1_EDA_RegresionLogistica.ipynb
│   ├── 2_GradientBoosting_Optimizacion.ipynb
│   └── 3_AprendizajeNoSupervisado.ipynb
├── Documentacion/
│   └── Reporte de Modelos.pdf
├── images/
├── requirements.txt
└── README.md
```

## Autor

**Alexis Sircelj**, Data Scientist
[LinkedIn](https://www.linkedin.com/in/alexis-sircelj) · [GitHub](https://github.com/Sirelois)
