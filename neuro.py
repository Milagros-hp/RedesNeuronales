"""
neuro.py
Aplicación web de Redes Neuronales (MLP) basada en el material de Joaquín Amat Rodrigo
Ejecutar con: streamlit run neuro.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import scipy.stats as stats
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import warnings, io, os
warnings.filterwarnings("ignore")

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ==========================================
# CONFIGURACIÓN DE PÁGINA
# ==========================================
st.set_page_config(page_title="Redes Neuronales (MLP)", layout="wide")

st.title("🧠 Redes Neuronales de Entradas Múltiples (MLP)")
st.markdown("""
Aplicación web basada en **Joaquín Amat Rodrigo** y el curso de **Análisis Multivariado (M.Sc. Milton Edward Humpiri Flores)**  
para demostrar el uso de **MLPClassifier**, **MLPRegressor** y **TensorFlow/Keras** con *scikit-learn* y *Streamlit*.
""")

# ==========================================
# SECCIÓN 0 - CONCEPTOS MISO / MIMO
# ==========================================
st.header("🔹 Introducción a Redes Neuronales de Entradas Múltiples")

st.markdown("""
- **MISO (Entrada múltiple, salida única)** → Regresión o clasificación simple (ej. precio de casas)
- **MIMO (Entrada múltiple, salida múltiple)** → Predicciones simultáneas (ej. diagnóstico múltiple)
""")

# ==========================================
# FUNCIONES DE ACTIVACIÓN
# ==========================================
st.header("⚙️ Funciones de Activación y Errores")

x = np.linspace(-5, 5, 200)
relu = np.maximum(0, x)
sigmoid = 1 / (1 + np.exp(-x))
tanh = np.tanh(x)

fig_act, ax_act = plt.subplots()
ax_act.plot(x, relu, label="ReLU", linewidth=2)
ax_act.plot(x, sigmoid, label="Sigmoid", linewidth=2)
ax_act.plot(x, tanh, label="Tanh", linewidth=2)
ax_act.set_title("Funciones de activación comunes")
ax_act.legend()
st.pyplot(fig_act)

# ==========================================
# 📂 CARGA DE ARCHIVO PERSONALIZADO
# ==========================================
st.header("📂 Carga de archivo personalizado")

st.markdown("""
Sube tu propio archivo **CSV o Excel (.xlsx)** para entrenar un modelo MLP.
El sistema detectará si es de **clasificación** o **regresión** automáticamente.
""")

uploaded_file = st.file_uploader("Sube tu archivo", type=["csv", "xlsx"])

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            user_df = pd.read_csv(uploaded_file)
        else:
            user_df = pd.read_excel(uploaded_file)
        
        st.success(f"✅ Archivo cargado correctamente: **{uploaded_file.name}**")
        st.dataframe(user_df.head())

        target_col = st.selectbox("🎯 Selecciona la columna objetivo (variable a predecir):", user_df.columns)
        X_user = user_df.drop(target_col, axis=1)
        y_user = user_df[target_col]

        # Detectar tipo de problema
        if y_user.dtype == 'object' or len(np.unique(y_user)) <= 10:
            problem_type = "clasificación"
        else:
            problem_type = "regresión"

        st.info(f"🔎 Tipo detectado: **{problem_type.upper()}**")

        X_user = pd.get_dummies(X_user, drop_first=True)
        X_train, X_test, y_train, y_test = train_test_split(X_user, y_user, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        if problem_type == "regresión":
            model_user = MLPRegressor(hidden_layer_sizes=(20,10), max_iter=1000, random_state=42)
            model_user.fit(X_train, y_train)
            preds_user = model_user.predict(X_test)
            rmse_user = np.sqrt(mean_squared_error(y_test, preds_user))
            st.success(f"✅ RMSE con tus datos: {rmse_user:,.2f}")

            fig_user, ax_user = plt.subplots()
            ax_user.scatter(y_test, preds_user, alpha=0.6)
            ax_user.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
            ax_user.set_xlabel("Valor real")
            ax_user.set_ylabel("Predicción")
            st.pyplot(fig_user)

        else:
            model_user = MLPClassifier(hidden_layer_sizes=(16,8), max_iter=1000, random_state=42)
            model_user.fit(X_train, y_train)
            y_pred = model_user.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            st.success(f"✅ Precisión con tus datos: {acc*100:.2f}%")

            cm = confusion_matrix(y_test, y_pred)
            fig_cm, ax_cm = plt.subplots()
            ConfusionMatrixDisplay(cm).plot(ax=ax_cm)
            st.pyplot(fig_cm)

    except Exception as e:
        st.error(f"⚠️ Error al procesar el archivo: {e}")

# ==========================================
# SECCIÓN 1 - CLASIFICACIÓN (make_blobs)
# ==========================================
st.header("1️⃣ Clasificación con MLPClassifier")

samples = st.slider("Número de muestras:", 200, 1000, 500, 50)
centers = st.slider("Número de clases:", 2, 5, 3, 1)
std = st.slider("Desviación estándar:", 0.5, 3.0, 1.2, 0.1)

X, y = make_blobs(n_samples=samples, centers=centers, cluster_std=std, random_state=42)
clf = MLPClassifier(hidden_layer_sizes=(20,20), solver="lbfgs", max_iter=2000, random_state=42)
clf.fit(X, y)

xx, yy = np.meshgrid(np.linspace(X[:,0].min()-1, X[:,0].max()+1, 300),
                     np.linspace(X[:,1].min()-1, X[:,1].max()+1, 300))
Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

fig1, ax = plt.subplots()
ax.contourf(xx, yy, Z, alpha=0.3)
ax.scatter(X[:,0], X[:,1], c=y, edgecolor='black')
st.pyplot(fig1)
st.write(f"**Precisión:** {clf.score(X, y)*100:.2f}%")

# ==========================================
# SECCIÓN 2 - REGRESIÓN (Saratoga Houses)
# ==========================================
st.header("2️⃣ Regresión con MLPRegressor (Saratoga Houses)")

# Ruta local preferida
local_path = "SaratogaHouses.csv"
url = "https://raw.githubusercontent.com/JoaquinAmatRodrigo/Estadistica-machine-learning-python/master/data/SaratogaHouses.csv"

try:
    if os.path.exists(local_path):
        datos = pd.read_csv(local_path)
        st.success("✅ Dataset local cargado correctamente.")
    else:
        st.warning("⚠️ No se encontró el dataset local. Intentando descargar desde GitHub...")
        datos = pd.read_csv(url)
        st.success("✅ Dataset descargado correctamente desde GitHub.")
except Exception as e:
    st.error(f"⚠️ No se pudo acceder al dataset real. Usando datos sintéticos.\n\nDetalles: {e}")
    rng = np.random.default_rng(42)
    datos = pd.DataFrame({
        "precio": rng.normal(300000, 50000, 200),
        "metros_totales": rng.normal(200, 50, 200),
        "antiguedad": rng.integers(0, 100, 200)
    })

# Renombrar columnas si corresponde
if "precio" not in datos.columns:
    datos.columns = ["precio", "metros_totales", "antiguedad", "precio_terreno",
                     "metros_habitables", "universitarios", "dormitorios",
                     "chimenea", "banyos", "habitaciones", "calefaccion",
                     "consumo_calefacion", "desague", "vistas_lago",
                     "nueva_construccion", "aire_acondicionado"]

st.subheader("📊 Vista previa de los datos")
st.dataframe(datos.head())

# ==========================================
# ANÁLISIS EXPLORATORIO
# ==========================================
st.subheader("🔎 Análisis Exploratorio de los Datos")

# Tipos de variables
buffer_info = io.StringIO()
datos.info(buf=buffer_info)
st.text(buffer_info.getvalue())

# Valores ausentes
st.write("**Valores ausentes por columna:**")
st.write(datos.isna().sum().sort_values())

# Distribución de la variable respuesta
fig_price, ax_price = plt.subplots(figsize=(6, 3))
sns.histplot(datos["precio"], kde=True, ax=ax_price, color="royalblue")
ax_price.set_title("Distribución del Precio de las Viviendas")
st.pyplot(fig_price)

# Variables numéricas
columnas_numeric = datos.select_dtypes(include=['float64', 'int']).columns.drop('precio')
fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(12, 7))
axes = axes.flatten()
for i, col in enumerate(columnas_numeric):
    sns.histplot(datos[col], kde=True, ax=axes[i], color="orange", alpha=0.4)
    axes[i].set_title(col, fontsize=8)
plt.tight_layout()
st.pyplot(fig)

# Variables categóricas
st.write("**Variables categóricas:**")
columnas_object = datos.select_dtypes(include=['object']).columns
fig_cat, axes = plt.subplots(nrows=3, ncols=3, figsize=(12, 6))
axes = axes.flatten()
for i, col in enumerate(columnas_object):
    datos[col].value_counts().plot.barh(ax=axes[i])
    axes[i].set_title(col)
for i in range(len(columnas_object), 9):
    fig_cat.delaxes(axes[i])
plt.tight_layout()
st.pyplot(fig_cat)

# Unificar niveles en 'chimenea'
dic_replace = {'2': "2_mas", '3': "2_mas", '4': "2_mas"}
datos['chimenea'] = datos['chimenea'].astype(str).replace(dic_replace)
st.write("**Valores de chimenea después de unificación:**")
st.write(datos['chimenea'].value_counts())

# ==========================================
# DIVISIÓN TRAIN / TEST
# ==========================================
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    datos.drop('precio', axis=1),
    datos['precio'],
    test_size=0.2,
    random_state=42,
    shuffle=True
)
st.write("✅ División de datos completada: 80% entrenamiento, 20% prueba.")

# ==========================================
# PREPROCESAMIENTO + PIPELINE
# ==========================================
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

numeric_cols = X_train.select_dtypes(include=['float64', 'int']).columns.to_list()
cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.to_list()

numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, cat_cols)
    ]
)

pipe = Pipeline(steps=[
    ('preprocessing', preprocessor),
    ('modelo', MLPRegressor(solver='lbfgs', max_iter=1000, random_state=42))
])

# ==========================================
# OPTIMIZACIÓN DE HIPERPARÁMETROS
# ==========================================
st.subheader("🔧 Optimización de Hiperparámetros (RandomizedSearchCV)")

param_distributions = {
    'modelo__hidden_layer_sizes': [(10,), (20,), (10, 10)],
    'modelo__alpha': np.logspace(-3, 3, 10),
    'modelo__learning_rate_init': [0.001, 0.01]
}

grid = RandomizedSearchCV(
    estimator=pipe,
    param_distributions=param_distributions,
    n_iter=20,
    scoring='neg_mean_squared_error',
    cv=3,
    random_state=42,
    n_jobs=-1
)

with st.spinner("Entrenando modelo y buscando la mejor configuración..."):
    grid.fit(X_train, y_train)

st.success("✅ Optimización completada")

resultados = pd.DataFrame(grid.cv_results_)
mejores = resultados.filter(regex='(param.*|mean_t|std_t)').sort_values('mean_test_score', ascending=False).head(5)
st.dataframe(mejores)

# ==========================================
# EVALUACIÓN FINAL
# ==========================================
modelo_final = grid.best_estimator_
preds = modelo_final.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
st.success(f"📉 Error de test (RMSE): {rmse:,.2f}")

fig_final, ax_final = plt.subplots()
ax_final.scatter(y_test, preds, alpha=0.6)
ax_final.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
ax_final.set_xlabel("Valor real")
ax_final.set_ylabel("Predicción")git
ax_final.set_title("Predicción final del precio de viviendas (MLPRegressor)")
st.pyplot(fig_final)

# ==========================================
# CONCLUSIÓN
# ==========================================
st.subheader("📘 Conclusión")
st.markdown(f"""
- El modelo óptimo encontrado fue:  
  **{modelo_final['modelo']}**
- Error cuadrático medio (RMSE): **{rmse:,.2f}**
- Este modelo utiliza una red neuronal MLP para predecir precios de viviendas con variables numéricas y categóricas.
""")
