# Dataset (no incluido en el repositorio)

El modelo ya viene **entrenado** en la carpeta `models/`, por lo que **no se
necesita descargar nada para ejecutar el sistema** (`python main.py`).

El dataset crudo solo hace falta si se desea **reentrenar** el modelo o
**regenerar** la auditoría EDA:

- **Nombre:** Jigsaw Toxic Comment Classification Challenge
- **Fuente:** Kaggle (público) —
  <https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data>
- **Archivo:** descargar `train.csv` y guardarlo en esta carpeta como
  `data/dataset/jigsaw_train.csv` (~66 MB, ~159,571 comentarios).

Con el archivo en su lugar:

```bash
python -m ml.eda                  # regenera data/eda/
python -m ml.train_jigsaw_model   # reentrena models/
```
