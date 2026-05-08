import os
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

try:
    from google import genai
except Exception:
    genai = None


st.set_page_config(
    page_title="Riesgo actuarial",
    page_icon="📊",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent


def buscar_archivo(*nombres):
    """Busca archivos con nombre normal o con sufijo (1)."""
    for nombre in nombres:
        ruta = BASE_DIR / nombre
        if ruta.exists():
            return ruta
    st.error(f"No encontré ninguno de estos archivos: {', '.join(nombres)}")
    st.stop()


@st.cache_resource
def cargar_modelo():
    ruta_modelo = buscar_archivo(
        "kmeans_riesgo_actuarial.pkl",
        "kmeans_riesgo_actuarial(1).pkl"
    )
    return joblib.load(ruta_modelo)


@st.cache_data
def cargar_metadata():
    ruta_meta = buscar_archivo(
        "model_metadata.json",
        "model_metadata(1).json"
    )
    with open(ruta_meta, "r", encoding="utf-8") as f:
        return json.load(f)


def obtener_api_key():
    """
    Reconoce la API key de Google desde:
    1. Streamlit Secrets: GOOGLE_API_KEY
    2. Variable de entorno: GOOGLE_API_KEY
    3. Entrada manual en la barra lateral
    """
    api_key = None

    try:
        api_key = st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        api_key = None

    if not api_key:
        api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        api_key = st.sidebar.text_input(
            "Google API Key",
            type="password",
            help="También puede configurarse como GOOGLE_API_KEY en Streamlit Secrets."
        )

    return api_key


def generar_explicacion_ia(api_key, datos_cliente, resultado):
    if not api_key or genai is None:
        return None

    prompt = f"""
    Actúa como asistente académico de gerencia informática.
    Explica en español, de forma breve y clara, el siguiente resultado de riesgo actuarial.

    Datos del cliente:
    {datos_cliente}

    Resultado del modelo:
    {resultado}

    Importante:
    - No inventes certeza clínica ni financiera.
    - Explica que es una estimación basada en clustering K-means.
    - Usa tono profesional y didáctico.
    """

    try:
        client = genai.Client(api_key=api_key)
        respuesta = client.models.generate_content(
            model="gemini-1.5-flash",
            contents=prompt
        )
        return respuesta.text
    except Exception as e:
        return f"No se pudo generar explicación con IA. Detalle: {e}"


modelo = cargar_modelo()
metadata = cargar_metadata()
api_key = obtener_api_key()

mapa_riesgo = metadata.get("mapa_riesgo", {})
silhouette = metadata.get("silhouette_score", "N/D")

st.title("Estimador de riesgo actuarial")
st.write(
    "Aplicación sencilla basada en el modelo K-means entrenado en el notebook. "
    "El resultado es una estimación didáctica, no una decisión médica ni financiera."
)

with st.form("formulario_cliente"):
    st.subheader("Datos del cliente")

    age = st.number_input("Edad", min_value=18, max_value=100, value=45)
    sex = st.selectbox("Sexo", ["male", "female"])
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=31.2, step=0.1)
    children = st.number_input("Número de hijos", min_value=0, max_value=10, value=2)
    smoker = st.selectbox("Fumador", ["yes", "no"])
    region = st.selectbox(
        "Región",
        ["southwest", "southeast", "northwest", "northeast"]
    )
    charges = st.number_input(
        "Cargos médicos",
        min_value=0.0,
        max_value=100000.0,
        value=28000.0,
        step=100.0
    )

    enviar = st.form_submit_button("Estimar riesgo")

if enviar:
    cliente = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
        "charges": charges
    }])

    cluster = int(modelo.predict(cliente)[0])
    riesgo = mapa_riesgo.get(str(cluster), f"Cluster {cluster}")

    explicaciones = {
        "Bajo": "Perfil agrupado con menor costo médico promedio.",
        "Medio": "Perfil agrupado con costo y factores de riesgo intermedios.",
        "Alto": "Perfil agrupado con mayor costo médico promedio y/o factores relevantes."
    }

    resultado = {
        "cluster": cluster,
        "riesgo_actuarial": riesgo,
        "silhouette_score_modelo": silhouette
    }

    st.subheader("Resultado")
    st.metric("Riesgo actuarial estimado", riesgo)
    st.write(f"Cluster asignado: **{cluster}**")
    st.info(explicaciones.get(riesgo, "Resultado generado por el modelo de clustering."))

    with st.expander("Ver datos enviados al modelo"):
        st.dataframe(cliente, use_container_width=True)

    with st.expander("Ver salida técnica"):
        st.json(resultado)

    explicacion_ia = generar_explicacion_ia(api_key, cliente.to_dict(orient="records")[0], resultado)

    if explicacion_ia:
        st.subheader("Explicación generada con Google Gemini")
        st.write(explicacion_ia)
    else:
        st.caption(
            "Para activar la explicación con IA, configure GOOGLE_API_KEY en Streamlit Secrets "
            "o como variable de entorno."
        )

st.sidebar.subheader("Configuración")
if api_key:
    st.sidebar.success("API key de Google reconocida")
else:
    st.sidebar.warning("API key de Google no configurada")

st.sidebar.write("Modelo: K-means")
st.sidebar.write(f"Silhouette score: {silhouette}")
