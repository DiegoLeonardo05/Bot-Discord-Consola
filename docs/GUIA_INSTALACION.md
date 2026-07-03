# Guía de Instalación y Ejecución

**Proyecto:** Sistema Predictivo Inteligente — Bot Moderador de Toxicidad
**Modalidad de prueba:** Consola + Dashboard web (no requiere cuenta ni token de Discord)

Esta guía explica cómo instalar y ejecutar el sistema en cualquier computadora
(Windows, macOS o Linux) en aproximadamente 5 minutos.

---

## 1. Requisitos previos

| Requisito | Detalle |
|---|---|
| Python | Versión 3.11 o superior (probado con 3.14) |
| Internet | Solo la primera vez (instala librerías y recursos de NLTK) |
| Navegador web | Cualquiera (Chrome, Firefox, Edge) para el dashboard |

Para verificar la versión de Python instalada, abrir una terminal y escribir:

```bash
python --version
```

> En algunos sistemas el comando es `python3` en lugar de `python`.

---

## 2. Descargar el proyecto

**Opción A — Con Git:**

```bash
git clone <URL-del-repositorio>
cd <carpeta-del-repositorio>
```

**Opción B — Sin Git:** en la página de GitHub, botón verde **Code → Download ZIP**,
descomprimir y abrir una terminal dentro de la carpeta descomprimida.

---

## 3. Instalar dependencias

Dentro de la carpeta del proyecto, ejecutar estos comandos una sola vez:

**Windows (PowerShell o CMD):**

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

La instalación descarga las librerías del proyecto (NLTK, scikit-learn,
Streamlit, etc.). El modelo de red neuronal ya viene entrenado en la carpeta
`models/`, por lo que **no es necesario entrenar nada**.

---

## 4. Ejecutar el sistema

Un solo comando levanta todo:

```bash
python main.py
```

Al arrancar:

1. Se abre automáticamente el **dashboard** en el navegador
   (si no se abre solo, entrar a <http://localhost:8501>).
2. La **consola** queda lista con el mensaje
   `======== BOT MODERADOR - PIPELINE DE 5 PASOS ========`.

---

## 5. Cómo probarlo

Escribir cualquier frase en la consola (por ejemplo una frase con groserías o
amenazas) y presionar Enter. El sistema mostrará el recorrido completo:

- **Paso 1** — Entrada cruda del usuario.
- **Paso 2** — Limpieza NLP: normalización con Regex, tokenización con NLTK,
  remoción de stopwords personalizadas y stemming (SnowballStemmer).
- **Paso 3** — Vectorización semántica a un vector de 5 dimensiones [X1..X5].
- **Paso 4** — Predicción de la red neuronal MLP: scores por categoría
  (toxic, obscene, threat, insult, etc.) y nivel de riesgo.
- **Paso 5** — Veredicto amigable y acción de moderación que tomaría el bot.

Cada frase analizada queda registrada como incidente. Para verla reflejada en
las gráficas del **dashboard**, refrescar la pestaña del navegador (tecla F5).
El dashboard también incluye una pestaña de prueba manual para analizar frases
directamente desde el navegador.

Entradas vacías, símbolos sueltos o texto sin contenido analizable **no cierran
el programa**: el manejo de excepciones (`try-except`) muestra un aviso amigable
y la consola sigue funcionando.

Para terminar, escribir `salir` (o presionar `Ctrl+C`). Esto cierra la consola
y el dashboard juntos.

---

## 6. Solución de problemas

| Problema | Solución |
|---|---|
| `python` no se reconoce | Usar `python3`, o reinstalar Python marcando "Add to PATH" |
| El navegador no se abre | Entrar manualmente a <http://localhost:8501> |
| Puerto 8501 ocupado | Cerrar otras apps de Streamlit y volver a ejecutar |
| Aviso "No se pudo iniciar el dashboard" | La consola sigue funcionando sola; verificar que `pip install -r requirements.txt` terminó sin errores |
| Error al cargar el modelo | Verificar que la carpeta `models/` se descargó completa (≈60 MB) |

---

## 7. Ejecutar las pruebas automatizadas (opcional)

El proyecto incluye una suite de pruebas unitarias:

```bash
python -m pytest -q --ignore=tests/ml/test_e2e_integration.py --ignore=tests/ml/test_run_full_pipeline.py
```

---

## 8. Nota sobre el dataset

El repositorio **no incluye** el dataset de entrenamiento (Jigsaw Toxic
Comment, ~66 MB de Kaggle) porque no es necesario para ejecutar el sistema:
el modelo ya viene entrenado en `models/` y los reportes de auditoría EDA
vienen precalculados en `data/eda/`. Si se desea reentrenar desde cero,
`data/dataset/README.md` indica de dónde descargarlo y qué comandos usar.
