# Modelo ML real con Jigsaw

Capa complementaria de Machine Learning para clasificacion multietiqueta de toxicidad,
entrenada con el dataset **Jigsaw Toxic Comment Classification Challenge**.

## Setup NLTK

Instalar dependencias y descargar los corpora de NLTK antes de entrenar o usar
un vectorizador MLP ya entrenado:

```bash
pip install -r requirements.txt
python -m ml.text_preprocessing --setup
```

Demo del pipeline NLP:

```bash
python -m ml.text_preprocessing "Eres un idiota, no sirves para nada"
python -m ml.text_preprocessing --mode lemma "you are running like idiots"
```

La salida muestra `raw`, `cleaned`, `tokens`, `sin_stopwords` y `procesado`.
Si existe `models/tfidf_vectorizer.joblib`, tambien muestra la forma de la
matriz TF-IDF y cuantos componentes no-cero tiene el texto.

## Entrenamiento MLP (offline)

Colocar el CSV en `data/dataset/jigsaw_train.csv` y ejecutar:

```bash
python -m ml.train_mlp_model --csv data/dataset/jigsaw_train.csv --nlp-mode stem
```

El entrenador compara cuatro modelos con el mismo split y el mismo vectorizador
TF-IDF. Ese vectorizador usa `NltkPreprocessor` como tokenizer: limpieza Regex,
tokenizacion NLTK, stopwords ES+EN y stemming o lematizacion. Jigsaw es ingles,
por eso el modo `stem` usa `stem_lang="english"` para produccion.

- `baseline_logreg`: referencia academica con LogisticRegression.
- `mlp_A_shallow`: `MLPClassifier(hidden_layer_sizes=(64,))`.
- `mlp_B_medium`: `MLPClassifier(hidden_layer_sizes=(128, 64))`.
- `mlp_C_deep`: `MLPClassifier(hidden_layer_sizes=(256, 128, 64))`.

Los MLP usan `early_stopping=True` y `alpha=1e-4`. El ganador se elige por
`f1_macro` en test entre los tres MLP y queda como modelo de produccion.

Artefactos generados en `models/`:

- `toxic_classifier.joblib`: mejor MLP.
- `tfidf_vectorizer.joblib`: vectorizador compartido.
- `model_meta.json`: modelo ganador, arquitectura y metadatos.
- `model_comparison.json`: metricas train/test de los cuatro modelos.
- `confusion_matrices.json`: matriz de confusion multietiqueta por modelo.
- `classification_report.txt`: reporte legible del mejor MLP.

Para leer los resultados, revisar primero `model_comparison.json`: la clave
`winner` indica el MLP seleccionado y cada modelo contiene `train`, `test` y
`overfit_gap_f1_macro`. En `confusion_matrices.json`, cada etiqueta guarda
`tn`, `fp`, `fn`, `tp`; la suma de esos cuatro valores equivale al tamano del
conjunto de test para esa etiqueta. `model_meta.json` registra
`nlp_pipeline`, `nlp_mode` y `nlp_stem_lang`.

## Baseline LogReg

El entrenador anterior queda disponible como baseline independiente:

```bash
python -m ml.train_jigsaw_model --csv data/dataset/jigsaw_train.csv
```

## Prueba del predictor

```bash
python -m ml.predictor "you are an idiot"
```

## Verificacion end-to-end

Validar toda la cadena con datos sinteticos en un sandbox temporal:

```bash
python -m ml.run_full_pipeline
```

Correr solo las pruebas de integracion, que entrenan un modelo real tiny:

```bash
pytest -m integration -q
```

Correr la suite rapida sin integracion:

```bash
pytest -m "not integration" -q
```

## Arquitectura

- **Regex + NLTK + TF-IDF + MLPClassifier** para produccion.
- **TF-IDF + OneVsRestClassifier(LogisticRegression)** como baseline standalone.
- Artefactos en `models/` (`.joblib`, reportes JSON y reporte de texto)
- Fallback transparente: si no hay modelo entrenado, el bot opera normalmente.
- Fusion conservadora: `score_final[c] = max(score_actual[c], score_ml_real[c])`

Ver `SPEC_06_ML_REAL_JIGSAW_MODEL.md` para detalles completos.
