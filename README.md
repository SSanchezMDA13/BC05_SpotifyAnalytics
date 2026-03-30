# 🎵 Spotify Analytics Assistant — BC5

Asistente conversacional para explorar hábitos de escucha de Spotify mediante lenguaje natural.
Desarrollado como Business Case 5 del programa MDA13 de ISDI.

## ¿Qué hace?

Permite hacer preguntas en lenguaje natural sobre un historial de escucha de Spotify
y recibe como respuesta una visualización generada automáticamente. Por ejemplo:

- ¿Cuál es mi artista más escuchado?
- ¿A qué hora escucho más música?
- Compara mis artistas de verano vs invierno
- ¿Qué porcentaje de canciones salto?

## Arquitectura

La app usa una arquitectura **text-to-code**: el LLM no recibe los datos, sino la
descripción de su estructura. Genera código Python que la app ejecuta localmente
para producir la visualización.

## Stack

- [Streamlit](https://streamlit.io) — interfaz web
- [OpenAI API](https://platform.openai.com) — modelo gpt-4.1-mini
- [Pandas](https://pandas.pydata.org) — análisis de datos
- [Plotly](https://plotly.com/python/) — visualizaciones interactivas

## Puesta en marcha local

1. Clona el repositorio
2. Crea un entorno virtual y actívalo
3. Instala dependencias: `pip install -r requirements.txt`
4. Copia `.streamlit/secrets.toml.example` como `.streamlit/secrets.toml` y rellena la API key y contraseña
5. Ejecuta: `streamlit run app.py`

## Archivos

| Archivo | Descripción |
|---|---|
| `app.py` | Código principal de la aplicación |
| `streaming_history.json` | Dataset de escucha (~15.000 reproducciones) |
| `requirements.txt` | Dependencias fijadas |
| `.gitignore` | Excluye secrets del repositorio |

---

*Los datos son sintéticos y no corresponden a ningún usuario real de Spotify.*
