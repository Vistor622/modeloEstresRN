import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# ==========================
# CONFIGURACION
# ==========================

st.set_page_config(
    page_title="Predicción de Estrés",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ==========================
# TEMA (SWITCH)
# ==========================

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False  # claro por defecto

dark_mode = st.sidebar.toggle("Modo oscuro", value=st.session_state.dark_mode)
st.session_state.dark_mode = dark_mode

# ==========================
# ESTILOS
# ==========================

if dark_mode:
    st.markdown("""
<style>

/* ==========================
   FONDO GENERAL
========================== */
.stApp {
    background-color: #0b1220;
    color: #e5e7eb;
}

/* HEADER */
header[data-testid="stHeader"] {
    background-color: #0b1220 !important;
}

header[data-testid="stHeader"] * {
    color: #e5e7eb !important;
}

/* ==========================
   TEXTOS
========================== */
h1 {
    font-size: 34px;
    font-weight: 700;
    color: #ffffff;
}

h2, h3 {
    font-size: 22px;
    font-weight: 600;
    color: #f1f5f9;
}

p, div {
    font-size: 17px;
    color: #e5e7eb;
}

small, span {
    color: #94a3b8 !important;
}

/* ==========================
   SIDEBAR
========================== */
section[data-testid="stSidebar"] {
    background-color: #020617;
}

/* ==========================
   TARJETAS
========================== */
.card {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 15px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
}

/* ==========================
   SLIDERS
========================== */
.stSlider label {
    font-size: 18px !important;
    font-weight: 500;
    color: #f8fafc !important;
}

.stSlider div {
    color: #cbd5f5;
}

/* ==========================
   INPUTS (GENERAL)
========================== */
.stSelectbox label,
.stRadio label,
.stCheckbox label {
    color: #e2e8f0 !important;
}

/* ==========================
   SELECTBOX (CERRADO)
========================== */
div[data-baseweb="select"] > div {
    background-color: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    transition: all 0.2s ease;
}

div[data-baseweb="select"] > div:hover {
    border-color: #475569 !important;
}

div[data-baseweb="select"] span {
    color: #f8fafc !important;
}

div[data-baseweb="select"] svg {
    fill: #cbd5f5 !important;
}

/* ==========================
   DROPDOWN (FIX REAL)
========================== */

/* contenedor flotante */
div[data-baseweb="popover"] {
    background-color: transparent !important;
}

/* menú */
div[data-baseweb="menu"] {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    overflow: hidden;
}

/* opciones */
div[role="option"] {
    background-color: #1e293b !important;
    color: #e5e7eb !important;
}

/* hover */
div[role="option"]:hover {
    background-color: #334155 !important;
}

/* seleccionada */
div[aria-selected="true"] {
    background-color: #475569 !important;
}

/* ==========================
   BOTONES
========================== */
.stButton > button {
    background-color: transparent;
    color: #22c55e;
    border: 2px solid #22c55e;
    border-radius: 10px;
    height: 48px;
    width: 100%;
    font-size: 16px;
    font-weight: 600;
    transition: all 0.25s ease;
}

.stButton > button:hover {
    background-color: #22c55e;
    color: white;
    transform: translateY(-1px);
}

.stButton > button:active {
    transform: scale(0.98);
    background-color: #15803d;
}

.stButton > button:focus {
    outline: none;
    box-shadow: 0 0 0 2px rgba(34,197,94,0.4);
}

/* ==========================
   METRICAS
========================== */
div[data-testid="stMetricValue"] {
    font-size: 30px;
    font-weight: 700;
    color: #ffffff;
}

/* ==========================
   SCROLLBAR (PRO)
========================== */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #020617;
}

::-webkit-scrollbar-thumb {
    background: #334155;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #475569;
}

    </style>
    """, unsafe_allow_html=True)

else:
    st.markdown("""
    <style>
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
        font-size: 16px;
    }

    .card {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 15px;
        border: 1px solid #e2e8f0;
    }

    h1 {
        font-size: 30px;
        font-weight: 700;
    }

    h2, h3 {
        font-weight: 600;
    }

                /* BOTON PRINCIPAL */
.stButton > button {
    background-color: transparent;
    color: #15803d;
    border: 2px solid #15803d;
    border-radius: 10px;
    height: 48px;
    width: 100%;
    font-size: 16px;
    font-weight: 600;

    transition: all 0.25s ease;
}
                
/* HOVER (se rellena) */
.stButton > button:hover {
    background-color: #15803d;
    color: white;
    transform: translateY(-1px);
}


/* CLICK */
.stButton > button:active {
    transform: scale(0.98);
    background-color: #14532d;
}

/* FOCO (cuando navegas con teclado) */
.stButton > button:focus {
    outline: none;
    box-shadow: 0 0 0 2px rgba(34,197,94,0.4);
}

    section[data-testid="stSidebar"] {
        background-color: #f1f5f9;
    }

    div[data-testid="stMetricValue"] {
        font-size: 30px;
        font-weight: 700;
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================
# CARGAR MODELO
# ==========================

model = load_model("modelo_estres22.keras")
scaler = joblib.load("scaler_estres22.pkl")

try:
    media_estres = joblib.load("media_estres.pkl")
except:
    media_estres = 3

# ==========================
# MAPAS
# ==========================

semestre_map = {
    "1º-2º": 1,
    "3º-4º": 2,
    "5º-6º": 3,
    "7º-8º": 4,
    "9º-10º": 5
}

semestre_labels = {v: k for k, v in semestre_map.items()}

# ==========================
# SIDEBAR
# ==========================

st.sidebar.title("Configuración")

nivel_estudio = st.sidebar.selectbox(
    "Nivel de estudio",
    ["Ingenieria", "Licenciatura"]
)

semestre_label = st.sidebar.radio(
    "Semestre actual",
    list(semestre_map.keys())
)

semestre_actual = semestre_map[semestre_label]

st.sidebar.markdown("---")

ver_perfil = st.sidebar.checkbox("Perfil", True)
ver_comparacion = st.sidebar.checkbox("Comparación", True)
ver_recomendaciones = st.sidebar.checkbox("Recomendaciones", True)
activar_proyeccion = st.sidebar.checkbox("Proyección", False)

# ==========================
# PROYECCION CONFIG
# ==========================

if activar_proyeccion:

    opciones_futuras = [
        s for s in semestre_map.keys()
        if semestre_map[s] > semestre_actual
    ]

    if opciones_futuras:
        semestre_final_label = st.sidebar.radio(
            "Proyectar hasta",
            opciones_futuras
        )
        semestre_objetivo = semestre_map[semestre_final_label]
    else:
        semestre_objetivo = semestre_actual

# ==========================
# HEADER
# ==========================

st.markdown('<div class="card">', unsafe_allow_html=True)
st.title("Sistema de Predicción de Estrés Académico")
st.write("Evaluación del estado del estudiante basada en variables académicas")
st.markdown("""
Por favor, responda las siguientes preguntas de manera honesta, basándose en su experiencia durante el último mes. No existen respuestas correctas o incorrectas; lo importante es reflejar su situación real. Para las preguntas con escala del 1 al 5, considere que:

**1 = Nunca / Muy bajo**  
**2 = Rara vez / Bajo**  
**3 = Algunas veces / Moderado**  
**4 = Frecuentemente / Alto**  
**5 = Siempre / Muy alto**

Seleccione la opción que mejor describa su experiencia.
""")
st.markdown('</div>', unsafe_allow_html=True)

# ==========================
# VARIABLES (FORMATO ENCUESTA PRO)
# ==========================

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Cuestionario")

presion = st.slider(
    "¿Con qué frecuencia sientes presión por cumplir con tareas o trabajos?",
    1, 5, 3
)

abrumado = st.slider(
    "¿Con qué frecuencia te sientes abrumado por la cantidad de tareas o proyectos?",
    1, 5, 3
)

ansiedad = st.slider(
    "¿Con qué frecuencia sientes ansiedad antes de presentar un examen o entregar un trabajo importante?",
    1, 5, 3
)

tiempo = st.slider(
    "¿Con qué frecuencia sientes que no tienes suficiente tiempo para completar tus actividades?",
    1, 5, 3
)

cansancio = st.slider(
    "¿Con qué frecuencia te sientes cansado debido a la carga académica?",
    1, 5, 3
)

sueno = st.slider(
    "¿Con qué frecuencia duermes menos de lo que consideras necesario?",
    1, 5, 3
)

concentracion = st.slider(
    "¿Con qué frecuencia tienes dificultades para concentrarte debido al estrés?",
    1, 5, 3
)

celular = st.slider(
    "¿Con qué frecuencia revisas el celular mientras estudias?",
    1, 5, 3
)

estado_animo = st.slider(
    "¿Con qué frecuencia sientes que la carga académica afecta tu estado de ánimo?",
    1, 5, 3
)

st.markdown('</div>', unsafe_allow_html=True)

# ==========================
# VALIDACION
# ==========================

def datos_validos():
    valores = [
        presion, abrumado, ansiedad, tiempo,
        cansancio, sueno, concentracion,
        celular, estado_animo
    ]
    return all(v is not None for v in valores)

# ==========================
# BOTON
# ==========================

if st.button("Analizar"):

    if not datos_validos():
        st.error("Datos incompletos")
        st.stop()

    nivel_estudio_num = 0 if nivel_estudio == "Ingenieria" else 1

    datos = np.array([[
        nivel_estudio_num,
        semestre_actual,
        presion,
        abrumado,
        ansiedad,
        tiempo,
        cansancio,
        sueno,
        concentracion,
        celular,
        estado_animo
    ]])

    datos_scaled = scaler.transform(datos)
    estres_actual = model.predict(datos_scaled)[0][0]

    # ==========================
    # RESULTADO
    # ==========================

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Resultado")

    st.metric("Nivel de estrés", f"{estres_actual:.2f}")

    if ver_perfil:
        if estres_actual > 4:
            st.error("Alto riesgo")
        elif estres_actual > 3:
            st.warning("Estrés moderado")
        else:
            st.success("Estable")

    if ver_comparacion:
        if estres_actual > media_estres:
            st.warning("Por encima del promedio")
        else:
            st.success("Por debajo del promedio")

    if ver_recomendaciones:
        st.subheader("Recomendaciones")

        if sueno >= 4:
            st.write("Mejorar hábitos de sueño")
        if celular >= 4:
            st.write("Reducir uso del celular")
        if cansancio >= 4:
            st.write("Incorporar descansos")
        if ansiedad >= 4:
            st.write("Aplicar técnicas de relajación")

    st.markdown('</div>', unsafe_allow_html=True)

    # ==========================
    # PROYECCION
    # ==========================

    if activar_proyeccion:

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Proyección")

        estres_proyeccion = [estres_actual]
        labels = [semestre_labels[semestre_actual]]

        for sem in range(semestre_actual + 1, semestre_objetivo + 1):

            datos_f = np.array([[
                nivel_estudio_num,
                sem,
                presion,
                abrumado,
                ansiedad,
                tiempo,
                cansancio,
                sueno,
                concentracion,
                celular,
                estado_animo
            ]])

            datos_f = scaler.transform(datos_f)
            pred = model.predict(datos_f)[0][0]

            estres_proyeccion.append(pred)
            labels.append(semestre_labels[sem])

        for lbl, val in zip(labels, estres_proyeccion):
            st.write(f"{lbl}: {val:.2f}")

        plt.figure()
        # ==========================
        # ESTILO SEGÚN TEMA
        # ==========================

        if dark_mode:
            plt.style.use("dark_background")

            fig, ax = plt.subplots()
            fig.patch.set_facecolor("#1e293b")  # fondo de la figura
            ax.set_facecolor("#1e293b")         # fondo del área

            ax.spines['bottom'].set_color('#94a3b8')
            ax.spines['left'].set_color('#94a3b8')

            ax.tick_params(colors='#cbd5f5')
            ax.xaxis.label.set_color('#e5e7eb')
            ax.yaxis.label.set_color('#e5e7eb')
            ax.title.set_color('#f8fafc')

            color_linea = "#226ec5"  

        else:
            plt.style.use("default")

            fig, ax = plt.subplots()
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#ffffff")
            color_linea = "#226ec5"  


        x = range(len(labels))

        plt.plot(x, estres_proyeccion, marker='o', color=color_linea)
        plt.xticks(x, labels, rotation=30)
        plt.xlabel("Semestres")
        plt.ylabel("Nivel de estrés")

        st.pyplot(plt)

        if estres_proyeccion[-1] > estres_actual:
            st.error("Tendencia: aumento")
        elif estres_proyeccion[-1] < estres_actual:
            st.success("Tendencia: mejora")
        else:
            st.warning("Tendencia: estabilidad")

        st.markdown('</div>', unsafe_allow_html=True)