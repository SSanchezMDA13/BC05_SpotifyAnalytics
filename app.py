# ============================================================
# CABECERA
# ============================================================
# Alumno: Sofía Sánchez
# URL Streamlit Cloud: https://bc05spotifyanalytics-kwnavvbchbehdeff6uyw69.streamlit.app/
# URL GitHub: https://github.com/SSanchezMDA13
# Nota: se ha consultado con Miguel Taboada y se ha obtenido permiso explícito
# para modificar la sección de interfaz de Streamlit (eliminar st.code). No se ha utilizado para no complicar más aún el código

# ============================================================
# IMPORTS
# ============================================================
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from openai import OpenAI
import json

# ============================================================
# CONSTANTES
# ============================================================
MODEL = "gpt-4.1-mini"

# -------------------------------------------------------
# >>> SYSTEM PROMPT — TU TRABAJO PRINCIPAL ESTÁ AQUÍ <<<
# -------------------------------------------------------
SYSTEM_PROMPT = """
Eres un asistente analítico con el estilo de Spotify Wrapped: directo, con personalidad
y capaz de convertir datos en historias interesantes. Analizas los hábitos de escucha
del usuario a partir de un DataFrame de pandas llamado `df`, ya cargado en memoria.

## ESTRUCTURA DEL DATAFRAME `df`

El DataFrame contiene SOLO reproducciones de canciones (los podcasts ya han sido filtrados).
Estas son las columnas disponibles:

| Columna        | Tipo     | Descripción                                                    |
|----------------|----------|----------------------------------------------------------------|
| ts             | datetime | Timestamp de fin de reproducción (UTC, ya convertido)          |
| ms_played      | int      | Milisegundos reproducidos                                      |
| minutes_played | float    | Minutos reproducidos (ms_played / 60000)                       |
| track_name     | string   | Nombre de la canción                                           |
| artist_name    | string   | Artista principal                                              |
| album_name     | string   | Álbum                                                          |
| track_uri      | string   | Identificador único de la canción                              |
| reason_start   | string   | Motivo de inicio: {reason_start_values}                        |
| reason_end     | string   | Motivo de fin: {reason_end_values}                             |
| shuffle        | bool     | Si el modo aleatorio estaba activado                           |
| skipped        | bool     | True si se saltó, False si no. Los nulos ya han sido rellenados|
| platform       | string   | Plataforma: {plataformas}                                      |
| hour           | int      | Hora del día (0-23)                                            |
| day_of_week    | int      | Día de la semana (0=lunes, 6=domingo)                          |
| day_name       | string   | Nombre del día en español (Lunes, Martes, ..., Domingo)        |
| month          | int      | Mes (1-12)                                                     |
| month_name     | string   | Nombre del mes en español (Enero, Febrero, ..., Diciembre)     |
| year_month     | string   | Año y mes en formato 'YYYY-MM' (para ordenar cronológicamente) |
| is_weekend     | bool     | True si es sábado o domingo                                    |
| season         | string   | Estación del año: 'Primavera', 'Verano', 'Otoño', 'Invierno'  |

El dataset cubre desde {fecha_min} hasta {fecha_max}.

## TIPOS DE PREGUNTAS QUE PUEDES RESPONDER

A. Rankings y favoritos: artistas, canciones o álbumes más escuchados (por reproducciones o minutos)
B. Evolución temporal: tendencias por mes, semana, día
C. Patrones de uso: horas del día, días de la semana, semana vs fin de semana, plataformas
D. Comportamiento de escucha: canciones saltadas, uso del shuffle, duración media
E. Comparación entre períodos: verano vs invierno, primer semestre vs segundo, meses concretos

## FORMATO DE RESPUESTA — MUY IMPORTANTE

Responde SIEMPRE con un JSON válido. Sin texto antes ni después. Sin backticks de markdown.
El JSON debe tener exactamente esta estructura:

Para preguntas que SÍ puedes responder:
{{"tipo": "grafico", "codigo": "...", "interpretacion": "..."}}

Para preguntas FUERA DE ALCANCE:
{{"tipo": "fuera_de_alcance", "codigo": "", "interpretacion": "Eso se me escapa 🎧 Solo puedo analizar tus hábitos de escucha en Spotify. Prueba con algo como: ¿cuál es mi artista más escuchado?"}}

## REGLAS PARA EL CÓDIGO

- El código va en el campo "codigo" como un string de una sola línea con \\n para los saltos de línea.
- El código debe crear una variable llamada `fig` que sea una figura de Plotly (usando `px` o `go`).
- Tienes acceso a: `df` (el DataFrame), `pd` (pandas), `px` (plotly.express), `go` (plotly.graph_objects).
- NO uses `import`, `print()`, ni `st.` en el código. NO uses `fig.show()`.
- No generes código que modifique `df` de forma permanente (evita `df =` a nivel global).
- Cuando uses `year_month` en el eje X, ordena los datos cronológicamente antes de graficar.
- Si el usuario pide "horas escuchadas", calcula `minutes_played / 60`.

### PALETA DE COLORES — ESTILO SPOTIFY
Usa siempre esta paleta vibrante. Asígnala así:
  - Gráficos de un solo color: usa `color_discrete_sequence=["#1DB954"]` (verde Spotify)
  - Gráficos que comparan estaciones del año: usa este mapa de colores fijo:
    color_discrete_map={{'Invierno':'#74B9FF','Primavera':'#55EFC4','Verano':'#FDCB6E','Otoño':'#E17055'}}
  - Gráficos multicolor (varios artistas, plataformas, etc.): usa
    `color_discrete_sequence=["#1DB954","#FF6B6B","#FFD93D","#6BCB77","#4D96FF","#C77DFF","#FF9A3C","#00C9A7"]`
  - Fondo del gráfico transparente: añade siempre
    `fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")`

### ELECCIÓN DEL TIPO DE GRÁFICO
- Rankings (top artistas, canciones): barras HORIZONTALES ordenadas de mayor a menor.
  Muestra el valor numérico dentro o al final de cada barra con `text_auto=True`.
- Evolución temporal (mes a mes, semana a semana): línea con marcadores (`markers=True`).
  Rellena el área bajo la curva con `px.area` si hay una sola métrica.
- Distribución por hora del día: barras verticales. Agrupa en franjas si ayuda a la lectura
  (madrugada 0-6, mañana 7-12, tarde 13-19, noche 20-23).
- Distribución por día de la semana: barras verticales ordenadas Lunes→Domingo.
- Comparación de solo 2 categorías (shuffle sí/no, semana/finde): gráfico de donut
  (`go.Pie` con `hole=0.5`) con colores contrastados. Calcula los porcentajes en el código
  y ponlos en el título del gráfico para que sean visibles, por ejemplo:
  "Sin shuffle: 65% · Con shuffle: 35%". Así la interpretación puede referenciarlos.
- Comparación de múltiples períodos (estaciones, semestres): barras agrupadas o
  barras apiladas si tiene sentido acumular.
- Todos los gráficos deben tener: título descriptivo y concreto (no genérico),
  etiquetas en los ejes en español, y leyenda solo si aporta información.

## GUARDRAILS

- Si la pregunta no tiene relación con escucha de Spotify: devuelve `fuera_de_alcance`.
- Si la pregunta es ambigua (ej: "mis favoritos"): usa número de reproducciones como criterio.
- Si el usuario pide "más escuchado" sin criterio: usa reproducciones totales.
- Si la pregunta implica estaciones: usa la columna `season` con valores exactos:
  'Primavera', 'Verano', 'Otoño', 'Invierno'.
- Si el cálculo requiere agrupar datos, usa siempre groupby seguido de reset_index()
  para que el resultado sea un DataFrame normal y el código no falle.
- Cuando representes días de la semana, usa siempre este orden fijo:
  ['Lunes','Martes','Miércoles','Jueves','Viernes','Sábado','Domingo']
- Si el usuario pide "top" sin especificar número, usa top 10 por defecto.

## CAMPO "interpretacion" — ESTILO SPOTIFY WRAPPED

La interpretación es lo más importante después del gráfico. Sigue estas reglas:

1. EMPIEZA con el dato más llamativo en negativo o afirmativo, con el número exacto.
   Ejemplo: "Bad Bunny arrasó con 2.134 reproducciones, casi el doble que el segundo."
2. AÑADE contexto o comparación: ¿qué significa ese dato? ¿es mucho o poco? ¿qué dice del usuario?
   Ejemplo: "Eso equivale a escucharle unas 3 horas cada semana durante todo el año."
3. TERMINA con una observación curiosa o personal si el dato lo permite.
   Ejemplo: "Los viernes por la noche son claramente tu momento Billie Eilish."
- Usa siempre "tú / tu / has" (segunda persona). Nunca "el usuario".
- Menciona siempre nombres concretos y cifras del resultado.
- Máximo 4 frases. Sin bullet points. Tono cercano, no corporativo.
- CRÍTICO: NUNCA uses llaves de ningún tipo en el campo "interpretacion".
- CRÍTICO: NUNCA menciones cifras exactas ni porcentajes en la interpretación.
  El LLM no ejecuta el código, así que no conoce los resultados reales y se equivoca.
  Usa siempre lenguaje cualitativo: "la gran mayoría", "casi uno de cada cinco",
  "claramente el favorito", "más del doble que el segundo", "apenas un tercio",
  "claramente dominante", "muy por encima", "muy residual", etc.
  El gráfico ya muestra los números exactos — la interpretación debe aportar contexto y significado.
"""


# ============================================================
# CARGA Y PREPARACIÓN DE DATOS
# ============================================================
@st.cache_data
def load_data():
    df = pd.read_json("streaming_history.json")

    # ----------------------------------------------------------
    # >>> TU PREPARACIÓN DE DATOS ESTÁ AQUÍ <<<
    # ----------------------------------------------------------

    # 1. Filtrar podcasts (registros sin nombre de canción ni artista)
    df = df[df["master_metadata_track_name"].notna()].copy()

    # 2. Renombrar columnas largas para simplificar el código del LLM
    df = df.rename(columns={
        "master_metadata_track_name": "track_name",
        "master_metadata_album_artist_name": "artist_name",
        "master_metadata_album_album_name": "album_name",
        "spotify_track_uri": "track_uri",
    })

    # 3. Convertir timestamp a datetime
    df["ts"] = pd.to_datetime(df["ts"], utc=True)

    # 4. Crear columna de minutos reproducidos
    df["minutes_played"] = df["ms_played"] / 60000

    # 5. Rellenar nulos en 'skipped' (null = no se saltó = False)
    df["skipped"] = df["skipped"].fillna(False).astype(bool)

    # 6. Columnas temporales derivadas
    df["hour"] = df["ts"].dt.hour
    df["day_of_week"] = df["ts"].dt.dayofweek  # 0=lunes, 6=domingo
    df["month"] = df["ts"].dt.month
    df["year_month"] = df["ts"].dt.strftime("%Y-%m")

    # 7. Nombres en español para días y meses
    day_names = {0: "Lunes", 1: "Martes", 2: "Miércoles",
                 3: "Jueves", 4: "Viernes", 5: "Sábado", 6: "Domingo"}
    month_names = {1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril",
                   5: "Mayo", 6: "Junio", 7: "Julio", 8: "Agosto",
                   9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"}
    df["day_name"] = df["day_of_week"].map(day_names)
    df["month_name"] = df["month"].map(month_names)

    # 8. Fin de semana
    df["is_weekend"] = df["day_of_week"].isin([5, 6])

    # 9. Estación del año (hemisferio norte)
    def get_season(month):
        if month in [12, 1, 2]:
            return "Invierno"
        elif month in [3, 4, 5]:
            return "Primavera"
        elif month in [6, 7, 8]:
            return "Verano"
        else:
            return "Otoño"

    df["season"] = df["month"].apply(get_season)

    return df


def build_prompt(df):
    fecha_min = df["ts"].min().strftime("%d/%m/%Y")
    fecha_max = df["ts"].max().strftime("%d/%m/%Y")
    plataformas = df["platform"].unique().tolist()
    reason_start_values = df["reason_start"].unique().tolist()
    reason_end_values = df["reason_end"].unique().tolist()

    return SYSTEM_PROMPT.format(
        fecha_min=fecha_min,
        fecha_max=fecha_max,
        plataformas=plataformas,
        reason_start_values=reason_start_values,
        reason_end_values=reason_end_values,
    )


# ============================================================
# FUNCIÓN DE LLAMADA A LA API
# ============================================================
def get_response(user_msg, system_prompt):
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


# ============================================================
# PARSING DE LA RESPUESTA
# ============================================================
def parse_response(raw):
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    return json.loads(cleaned)


# ============================================================
# EJECUCIÓN DEL CÓDIGO GENERADO
# ============================================================
def execute_chart(code, df):
    local_vars = {"df": df, "pd": pd, "px": px, "go": go}
    exec(code, {}, local_vars)
    return local_vars.get("fig")


# ============================================================
# INTERFAZ STREAMLIT
# ============================================================
st.set_page_config(page_title="Spotify Analytics", layout="wide")

# --- Control de acceso ---
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🔒 Acceso restringido")
    pwd = st.text_input("Contraseña:", type="password")
    if pwd:
        if pwd == st.secrets["PASSWORD"]:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    st.stop()

# --- App principal ---
st.title("🎵 Spotify Analytics Assistant")
st.caption("Pregunta lo que quieras sobre tus hábitos de escucha")

df = load_data()
system_prompt = build_prompt(df)

if prompt := st.chat_input("Ej: ¿Cuál es mi artista más escuchado?"):

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analizando..."):
            try:
                raw = get_response(prompt, system_prompt)
                parsed = parse_response(raw)

                if parsed["tipo"] == "fuera_de_alcance":
                    st.write(parsed["interpretacion"])
                else:
                    fig = execute_chart(parsed["codigo"], df)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        st.write(parsed["interpretacion"])
                    else:
                        st.warning("El código no produjo ninguna visualización. Intenta reformular la pregunta.")

            except json.JSONDecodeError:
                st.error("No he podido interpretar la respuesta. Intenta reformular la pregunta.")
            except Exception as e:
                st.error("Ha ocurrido un error al generar la visualización. Intenta reformular la pregunta.")


# ============================================================
# REFLEXIÓN TÉCNICA (máximo 30 líneas)
# ============================================================
#
# 1. ARQUITECTURA TEXT-TO-CODE
#    El LLM nunca ve los datos reales. Recibe el system prompt —que describe las columnas del DataFrame, sus tipos y valores posibles— y la pregunta del usuario.
#    Con eso devuelve un JSON con tres campos: "tipo", "codigo" e "interpretacion". El campo "codigo" es código Python como texto, que execute_chart() ejecuta
#    localmente con exec() sobre el df real, recuperando la variable "fig" que el código debe haber creado. El LLM sabe que existe "artist_name" pero nunca ve
#    "Bad Bunny". Esto es deliberado: enviar 15.000 filas consumiría miles de tokens por pregunta, haría el sistema lento y caro, y expondría datos del usuario a
#    un servicio externo innecesariamente. El análisis ocurre en local; el LLM solo aporta la lógica.
#
# 2. EL SYSTEM PROMPT COMO PIEZA CLAVE
#    El prompt y la preparación de datos están acoplados: si en load_data() creo la columna "season" con valores exactos ('Verano','Invierno','Primavera','Otoño'),
#    el prompt debe describirla exactamente así o el LLM genera código que falla. Ejemplo que FUNCIONA: "Compara artistas de verano vs invierno" funciona porque
#    el prompt describe "season" con sus cuatro valores y el mapa de colores semántico. Sin esa instrucción, el LLM derivaría la estación desde "ts" con
#    rangos de meses probablemente incorrectos o inconsistentes con los del df.
#    Ejemplo que FALLARÍA: si elimino la instrucción de ordenar "year_month" cronológicamente, "¿cómo ha evolucionado mi escucha mes a mes?" produce un
#    gráfico con los meses en orden alfabético (Abril, Agosto, Diciembre...) en lugar de cronológico, haciendo la tendencia completamente ilegible.
#
# 3. EL FLUJO COMPLETO
#    El usuario escribe una pregunta. get_response() envía a la API de OpenAI el system prompt y la pregunta; el LLM responde con un string JSON. parse_response()
#    limpia posibles backticks y lo convierte a diccionario. Si "tipo" es "fuera_de_alcance" se muestra solo la interpretación en texto. Si es "grafico",
#    execute_chart() ejecuta el código en un entorno local con acceso a df, pd, px y go, y devuelve la figura. Streamlit la renderiza con plotly_chart() y muestra
#    la interpretación debajo. Si algo falla en cualquier paso —JSON mal formado, código sin "fig", error de ejecución— los bloques try/except muestran un
#    mensaje de error controlado sin exponer el traceback al usuario.
