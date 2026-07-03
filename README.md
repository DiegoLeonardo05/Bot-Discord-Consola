# Bot-Discord-Consola

Sistema predictivo de moderación de toxicidad: un pipeline de NLP (Regex + NLTK +
stemming) que vectoriza texto y una red neuronal `MLPClassifier` entrenada sobre el
dataset Jigsaw Toxic Comment que predice el nivel de riesgo de un mensaje. El mismo
motor de análisis (`core/`) se reutiliza en dos modos:

- **Modo consola + dashboard** (usado para la defensa/evaluación): no requiere token
  de Discord. Un solo comando levanta una consola interactiva y un dashboard web.
- **Modo bot de Discord** (uso real): el mismo motor conectado a un servidor de
  Discord, con acciones de moderación reales (borrar mensaje, DM, timeout).

## Ejecución rápida (sin Discord)

```bash
pip install -r requirements.txt
python main.py
```

Esto abre el dashboard en `http://localhost:8501` y deja la consola lista para
escribir frases y ver el análisis paso a paso. Guía detallada con solución de
problemas en [`docs/GUIA_INSTALACION.md`](docs/GUIA_INSTALACION.md).

## Cómo funciona (flujo de 5 pasos)

1. **Entrada cruda** — el usuario escribe una frase en la consola.
2. **Limpieza NLP** — regex normaliza el texto (minúsculas, quita menciones/URLs/
   emojis/símbolos), `NLTK` tokeniza, se filtran stopwords (base en español +
   palabras propias del dominio del bot) y `SnowballStemmer` reduce a raíces.
3. **Vectorización** — las raíces se mapean a un vector semántico de 5 dimensiones
   `[X1..X5]` (toxicidad, obscenidad, amenaza, falla/urgencia técnica, urgencia),
   con fines explicativos del pipeline.
4. **Predicción real** — `core.analyzer.analyze_message` combina léxico
   mexicano/spanglish con el modelo entrenado (TF-IDF + `MLPClassifier [128, 64]`)
   y produce scores para las 6 categorías Jigsaw (`toxic`, `severe_toxic`,
   `obscene`, `threat`, `insult`, `identity_hate`) y un nivel de riesgo.
5. **Salida y registro** — se imprime un veredicto amigable con la acción sugerida;
   errores de entrada (vacía, sin contenido analizable) se capturan con
   `try/except` sin cerrar la consola. El incidente se registra en
   `logs/bot_actions.jsonl`, que alimenta las métricas del dashboard.

## Estructura del proyecto

```
main.py                  Punto de entrada de la demo: consola de 5 pasos +
                          lanza el dashboard Streamlit como subproceso.
simulacion_sistema_hibrido.py
                          Shim de compatibilidad: reexporta funciones del motor
                          modular (core/) con los nombres del script original.
requirements.txt         Dependencias del proyecto (versión de scikit-learn
                          fijada a la usada al entrenar los modelos).
.env.example              Plantilla de variables de entorno para el bot real
                          de Discord (token, canal de logs, roles, severidades).

app/                      Capa de demo en consola (independiente de Discord).
  console_runner.py        Runner de consola alternativo/histórico.
  log_bridge.py             Registra cada análisis de consola en el mismo
                            formato JSONL que usa el bot real, para que el
                            dashboard muestre los incidentes de la demo.
  pipeline_nlp_fase2.py     Pipeline NLP explicativo (regex, tokenización,
                            stopwords, stemming, vector 5D) usado por main.py.

bot/                       Capa del bot de Discord (modo producción).
  main.py                   Arranque del bot: carga configuración y credenciales.
  client.py                 Construye el cliente/intents de discord.py.
  config.py                 Lee y valida variables de entorno (.env).
  permissions.py            Verifica permisos del bot en el servidor/canal.
  sanitization.py           Redacta secretos (tokens, IDs) antes de loguear.
  actions.py                Decide y ejecuta acciones de moderación (borrar,
                            DM, timeout) según el nivel de riesgo.
  logs.py                   Publica embeds de incidentes en el canal de logs
                            y persiste cada evento en logs/bot_actions.jsonl.
  cogs/
    moderation_listener.py   Escucha mensajes nuevos/editados y los envía
                              al motor de análisis.
    moderation_commands.py   Comandos slash de moderación y consulta.

core/                      Motor de análisis, agnóstico de Discord.
  analyzer.py                Orquesta el pipeline completo: NLP + clasificación
                              + cálculo de riesgo + acción sugerida.
  nlp.py                     Preprocesamiento de texto en español (normalización,
                              tokens, stopwords, detección de spanglish/doble
                              sentido/humor negro).
  classifier.py               Léxico de groserías (mexicano y spanglish) y
                              fusión de scores léxicos con el modelo ML.
  risk.py                     Calcula el nivel de riesgo final y el mensaje
                              de acción según severidad.
  models.py                   Definición del dataclass ModerationResult.

ml/                        Entrenamiento y predicción del modelo de texto.
  predictor.py               Carga el modelo entrenado (.joblib) y predice
                              scores Jigsaw para un texto.
  text_preprocessing.py       Preprocesamiento NLTK usado al entrenar (inglés).
  train_mlp_model.py           Entrena y compara arquitecturas MLP (torneo de
                              tuning) contra un baseline de regresión logística.
  train_jigsaw_model.py        Script de entrenamiento del modelo principal.
  train_numeric_demo.py        Entrena un modelo tabular demostrativo de 5
                              features numéricas (no es el predictor de la demo).
  eda.py                      Genera el análisis exploratorio de datos (EDA).
  paths.py                    Rutas de dataset/modelos usadas por los scripts ml.
  README.md                    Notas específicas del subsistema de ML.

storage/                   Persistencia simple en JSON/JSONL.
  json_store.py               Helpers para leer/escribir JSON y JSONL.
  paths.py                    Rutas centralizadas de datos runtime/config.

dashboard/                 Panel web (Streamlit) de monitoreo y pruebas.
  streamlit_app.py            App principal: métricas, filtros y pestañas.
  manual_tester.py             Pestaña para analizar una frase manualmente.
  log_reader.py                 Lee y valida logs/bot_actions.jsonl.
  metrics.py                    Cálculo de métricas (conteos, por categoría,
                              por canal/usuario, filtros por fecha).
  eda_view.py / numeric_demo_view.py
                              Pestañas de EDA y del modelo numérico demo.
  formatters.py / ui_helpers.py / theme.py
                              Utilidades de formato, badges y colores por riesgo.

data/
  eda/                        Reportes EDA precalculados (balance de clases,
                              co-ocurrencia, estadísticas), usados por el dashboard.
  dataset/README.md           Explica de dónde descargar el dataset Jigsaw
                              si se quiere reentrenar (no incluido en el repo).

models/                    Artefactos del modelo ya entrenado (listos para usar).
  toxic_classifier.joblib     Red neuronal MLP entrenada (modelo principal).
  tfidf_vectorizer.joblib      Vectorizador TF-IDF asociado.
  model_meta.json               Metadatos del modelo ganador (arquitectura,
                              métricas, versión de scikit-learn).
  model_comparison.json         Comparativa del torneo de tuning (4 arquitecturas).
  classification_report.txt     Reporte de precisión/recall/F1 por categoría.
  confusion_matrices.json       Matrices de confusión por categoría.
  numeric_demo/                  Modelo tabular demostrativo (5 features
                              numéricas), independiente del predictor principal.

docs/
  GUIA_INSTALACION.md          Guía paso a paso de instalación y ejecución
                              (pensada para quien evalúa el proyecto).

tests/                     Suite de pruebas automatizadas (pytest).
```

## Pruebas

```bash
python -m pytest -q --ignore=tests/ml/test_e2e_integration.py --ignore=tests/ml/test_run_full_pipeline.py
```

Los dos módulos ignorados requieren el dataset completo descargado y no forman
parte de la verificación offline del proyecto.

## Modelo predictivo

Red neuronal `MLPClassifier` (capas ocultas `[128, 64]`) sobre vectores TF-IDF,
entrenada con 159,571 comentarios del dataset Jigsaw Toxic Comment, seleccionada
tras comparar 3 arquitecturas MLP y un baseline de regresión logística
(`models/model_comparison.json`). Detalles completos de metodología, métricas y
justificación de la arquitectura en el reporte técnico del proyecto.
