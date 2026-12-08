# Predicción de abandono de clientes

## Integrante

- Abigail Justiniano

## Descripción

En este proyecto trabajé con datos de clientes de una empresa de telecomunicaciones. El objetivo es predecir si un cliente va a abandonar el servicio o no, usando la variable `Churn`.

Para esta primera entrega utilicé solamente el archivo histórico, ya que es el que contiene el resultado real de `Churn`. Los archivos de producción y scoring quedan para una etapa posterior.

## Análisis de los datos

El dataset histórico tiene 7.043 filas y 21 columnas.

Durante el análisis encontré lo siguiente:

- 5.186 clientes no abandonaron el servicio.
- 1.857 clientes sí abandonaron el servicio.
- Hay 26 valores faltantes en la columna `TotalCharges`.
- `customerID` se usa solamente para identificar a cada cliente, por eso no se incluyó en el entrenamiento.
- La cantidad de clientes que no abandonan es mayor que la cantidad que sí lo hace.

También observé que el abandono cambia según el tipo de contrato:

- Contrato mensual: 38,73 % de abandono.
- Contrato de un año: 14,97 %.
- Contrato de dos años: 8,97 %.

Los clientes que abandonaron también tenían, en promedio, menos antigüedad y cargos mensuales más altos.

## Preparación de los datos

Separé las columnas numéricas de las categóricas para poder tratarlas de manera diferente.

Para las columnas numéricas:

- Completé los valores faltantes usando la mediana.
- Apliqué `StandardScaler` para escalar los valores.

Para las columnas categóricas:

- Completé los faltantes usando el valor más frecuente.
- Apliqué `OneHotEncoder` para convertir las categorías en valores que puedan usar los modelos.

Todo este procesamiento se encuentra dentro de un pipeline de scikit-learn. De esta manera, se aplican siempre los mismos pasos antes de usar el modelo.

Los datos se dividieron en entrenamiento y prueba. Usé `random_state=42` para poder repetir el resultado y `stratify=y` para conservar aproximadamente la misma proporción de clientes con y sin churn.

## Modelos probados

Probé tres modelos:

1. `DummyClassifier`, como resultado básico de referencia.
2. `LogisticRegression`.
3. `RandomForestClassifier`.

No comparé los modelos solamente por accuracy, porque el dataset tiene más clientes sin abandono que con abandono. También revisé precision, recall, F1 y ROC-AUC.

## Resultados

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7942 | 0.6627 | 0.4489 | 0.5353 | 0.8120 |
| Random Forest | 0.7864 | 0.6578 | 0.3978 | 0.4958 | 0.7896 |
| Dummy Classifier | 0.7360 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |

El modelo elegido fue regresión logística, porque tuvo el ROC-AUC más alto y también obtuvo mejores resultados de recall y F1 que random forest.

La matriz de confusión sobre las 1.409 filas de prueba queda en
`reports/confusion_matrices.csv`. La clase positiva es `Churn=Yes`.

| Modelo | Verdaderos negativos | Falsos positivos | Falsos negativos | Verdaderos positivos |
|---|---:|---:|---:|---:|
| Regresión logística | 952 | 85 | 205 | 167 |
| Random forest | 960 | 77 | 224 | 148 |
| Dummy Classifier | 1.037 | 0 | 372 | 0 |

El resultado del `DummyClassifier` muestra por qué no conviene mirar solamente accuracy. Aunque consiguió 73,60 % de accuracy, no detectó ningún cliente que fuera a abandonar el servicio.

El recall también es importante en este caso, porque un falso negativo representa a un cliente que el modelo considera estable, pero que en realidad va a abandonar. Esto puede hacer que la empresa no llegue a realizar una acción de retención a tiempo.

## Estructura del proyecto

```text
customer-churn-entrega1/
├── data/
│   └── raw/
├── docs/
│   └── RUNBOOK.md
├── metadata/
├── models/
├── monitoring/
├── reports/
├── src/
│   ├── api/
│   │   ├── main.py
│   │   └── schemas.py
│   ├── data/
│   │   └── eda.py
│   └── training/
│       └── train.py
├── tests/
│   ├── conftest.py
│   └── test_inference.py
├── .gitignore
├── .github/workflows/ci-cd.yml
├── compose.yaml
├── compose.prod.yaml
├── dvc.yaml
├── requirements.txt
└── README.md
```

## Instalación

Crear y activar un entorno virtual con Python 3.9:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
```

Instalar las dependencias:

```bash
pip install -r requirements.txt -r requirements-monitoring.txt
```

## Descargar los datos

Los datos y los resultados generados se versionan con DVC y se almacenan en DagsHub. No se suben directamente a GitHub.

Después de clonar el repositorio y configurar el acceso al almacenamiento remoto, se pueden descargar con:

```bash
dvc pull
```

## Ejecutar el proyecto

Para recuperar el modelo de la entrega, usar `dvc pull`. Las etapas `eda` y
`drift` pueden reproducirse por separado con `dvc repro eda` y
`dvc repro drift`. Para ejecutar el flujo completo de experimentación,
configurar previamente el entorno de MLflow según la sección de DagsHub:

```bash
dvc repro
```

Si DVC vuelve a ejecutar `train`, se generan nuevos Runs y una nueva versión en
el registro. Las pruebas, el build y el despliegue usan los artefactos fijados en
`dvc.lock`.

También se pueden ejecutar las etapas por separado:

```bash
python -m src.data.eda
python -m src.training.train
```

El análisis exploratorio queda guardado en `reports/eda_summary.txt`, la comparación de los modelos en `reports/model_comparison.csv` y el pipeline seleccionado en `models/churn_pipeline.joblib`.

El entrenamiento también genera `reports/confusion_matrices.csv` con los
recuentos de cada modelo sobre el mismo conjunto de prueba. Las filas reales
de cada matriz son `No` y `Yes`, y las columnas predichas siguen ese mismo
orden. El CSV registra `tn` (verdaderos negativos), `fp` (falsos positivos),
`fn` (falsos negativos) y `tp` (verdaderos positivos).
Cada falso negativo representa un cliente que iba a abandonar y que quedaría
fuera de una acción de retención dirigida a las predicciones positivas. El
recall permite ver qué proporción de los abandonos se detecta. La selección
del pipeline sigue ordenándose por ROC-AUC.

## Uso de DVC

DVC se utilizó para:

- Versionar el dataset histórico.
- Definir las etapas de análisis y entrenamiento.
- Guardar el modelo y los resultados.
- Poder reproducir el proyecto con `dvc repro`.
- Almacenar los archivos pesados en DagsHub.

## Limitaciones

En esta entrega se hizo una primera comparación con modelos simples. Todavía no se realizó ajuste de hiperparámetros ni se probó el modelo con datos nuevos de producción.

## Segundo parcial: experimentos con MLflow

En esta etapa agregué MLflow al entrenamiento de la primera entrega. Se mantienen
los tres modelos, la división de datos, la semilla 42 y la selección por ROC-AUC.
Uso MLflow 2.22.2, compatible con Python 3.9.

Cada ejecución guarda el nombre y los parámetros del modelo, las cinco métricas
y el pipeline completo como artefacto `pipeline`. El pipeline ganador se registra
en el Model Registry de DagsHub con el nombre `customer-churn`. Cada entrenamiento
completo crea tres ejecuciones y una nueva versión del modelo seleccionado.
La API usa la copia de `models/churn_pipeline.joblib`.

El entrenamiento guarda `models/churn_pipeline.metadata.json` junto al
`joblib`. Incluye `model_name` y `model_version` del Registry, `run_id`,
`git_commit`, `git_dirty`, `dataset_dvc` (ruta, algoritmo y hash),
`joblib_sha256` y `trained_at_utc` (inicio del entrenamiento en UTC).
El script coteja el CSV con su puntero DVC antes de entrenar y registra la
procedencia y la matriz de confusión en cada Run. Para identificar los bytes
servidos, un consumidor puede comparar su SHA-256 con el de la metadata.
Si `git_dirty` es verdadero, el commit por sí solo no describe todo el código
ejecutado. El modelo anterior conserva su archivo original. La metadata
corresponde a una nueva ejecución con registro exitoso.

La versión servida en la entrega final es `customer-churn` **versión 4**
del Model Registry de DagsHub. Su trazabilidad queda así:

| Evidencia | Valor |
|---|---|
| Histórico DVC | `data/raw/customer_churn_historical.csv` |
| MD5 del histórico | `178571792c566f067e3d16b5fb913026` |
| Commit de entrenamiento | `2830cd6fce5096db6d1efdfd9eac792320c921a5`, con `git_dirty: false` |
| Run ganador de MLflow | `33d30f0d982744f7ad9f871203f46c37` |
| Modelo registrado | `customer-churn` versión `4` |
| SHA-256 del `joblib` | `f8fb5a1e4a7b138223b680d1a710d9efd622989b5d4be4a12158ae6530929156` |

Cada pipeline incluye una `signature`, inferida con las 19 columnas originales
del conjunto de prueba y sus predicciones. Describe los nombres y tipos de las
entradas y el tipo de salida: una clase `0` (sin abandono) o `1` (con abandono)
por cliente. El `input_example` contiene tres filas reales de prueba, sin
`customerID` ni `Churn`, antes del preprocesamiento. La API envía esas mismas
columnas al pipeline y valida las categorías y rangos con Pydantic.

### Configurar DagsHub

Actualizar las dependencias y crear la configuración local:

```bash
pip install -r requirements.txt
cp .env.example .env
```

Completar `.env` localmente con la URI del repositorio en DagsHub, el usuario
y un token de acceso en `MLFLOW_TRACKING_PASSWORD`. No compartir ese archivo
ni agregarlo a Git: `.env` ya está ignorado. Los valores del ejemplo son ficticios.
Si un valor contiene caracteres especiales del shell, escribirlo entre comillas simples.

Cargar las variables en la terminal antes de entrenar:

```bash
set -a
source .env
set +a
python -m src.training.train
```

El script no carga `.env` automáticamente y avisa si falta alguna de las tres
variables. MLflow usa la misma URI para tracking y Model Registry; no requiere
levantar un servidor local. Las credenciales de DVC se configuran por separado.

También se puede usar `dvc repro` con las variables cargadas. Como DVC evita
repetir etapas sin cambios, para crear nuevas ejecuciones de MLflow se puede
ejecutar directamente el módulo de entrenamiento o usar `dvc repro --force train`.
Después se pueden consultar las ejecuciones y la versión registrada en la sección
de experimentos y modelos del repositorio en DagsHub.

Referencia: [integración de DagsHub con MLflow](https://dagshub.com/docs/integration_guide/mlflow_tracking/).

### Advertencias numéricas del entorno

En el entorno revisado (macOS ARM, Python 3.9 y NumPy 2.0.2 con BLAS Accelerate)
aparecen advertencias de división por cero, overflow y valores inválidos durante
operaciones matriciales. También se reprodujeron con matrices aleatorias pequeñas,
sin entrenar ningún modelo. El resultado fue finito y coincidió con un cálculo
alternativo con una diferencia máxima de aproximadamente `1e-14`.

El histórico no tiene infinitos numéricos; los 26 faltantes de `TotalCharges`
son los previstos y el pipeline los imputa. La causa probable está en la combinación
NumPy/Accelerate del entorno, aunque no se confirmó el origen exacto. Por eso
no cambié el modelo, el preprocesamiento ni oculté las advertencias.

## API de inferencia y pruebas

Al iniciar, la API carga una sola vez `models/churn_pipeline.joblib` y
`models/churn_pipeline.metadata.json`. Comprueba el SHA-256 antes de cargar el
pipeline. Si falta un archivo, la metadata es inválida o el hash difiere, el
servicio falla al iniciar. La inferencia funciona localmente con esos dos archivos.

Con el entorno virtual activado, ejecutar desde la raíz del proyecto:

```bash
pip install -r requirements.txt
# Recuperar el modelo y su metadata con el acceso DVC configurado.
dvc pull
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

La documentación interactiva está en `http://127.0.0.1:8000/docs`.
`GET /health` devuelve HTTP 200 con `status: "ok"`, `model_loaded: true`,
`model_name` y `model_version` del modelo cargado.

`POST /predict` recibe un solo cliente con estas 19 variables:

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "DSL",
  "OnlineSecurity": "Yes",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "Yes",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 50.0,
  "TotalCharges": 600.0
}
```

Se puede pegar el JSON en `/docs`, usando “Try it out”. La respuesta incluye
`prediction` (`Yes` o `No`), `probability` (probabilidad de abandono entre 0 y 1),
`risk_level`, `model_version` y `request_id`. La probabilidad siempre se refiere
a abandono, incluso cuando la clase predicha es `No`.

Usé `LOW` para probabilidades menores a 0,30, `MEDIUM` desde 0,30 hasta antes
de 0,60 y `HIGH` desde 0,60. Son cortes simples para separar riesgo bajo, casos
que merecen revisión y casos que conviene priorizar para retención. La clase
`Yes` o `No` sigue saliendo del clasificador original.

La API genera un UUID por solicitud. El `request_id` de la predicción coincide
con el header `X-Request-ID` y con el log. El header también aparece en las
respuestas de error.

El servicio registra eventos de una línea con el modelo y la versión al
arrancar. Por solicitud, registra método, endpoint, identificador, estado HTTP,
latencia en milisegundos y versión. Para una predicción correcta registra la
clase y el nivel de riesgo. El cuerpo del cliente queda fuera de los logs. En
local se ven en la terminal y con Compose se pueden seguir desde otra terminal
con `docker compose logs -f api`.

Pydantic valida la entrada y la salida con modelos separados. Todos los campos
son obligatorios, aunque `TotalCharges` puede ser `null`: se convierte en `NaN`
para que el pipeline aplique la imputación. Los números deben enviarse como
números, sin comillas; `SeniorCitizen` admite 0 o 1, `tenure` es entero no negativo
y los cargos son no negativos y finitos. Se admiten las categorías del diccionario
de datos. Se rechazan campos adicionales, incluidos `customerID` y `Churn`.
Las entradas inválidas devuelven HTTP 422. El DataFrame se ordena según las
columnas guardadas en el pipeline, independientemente del orden del JSON.

Para ejecutar las pruebas:

```bash
python -m pytest -q
```

Las pruebas usan `TestClient`, el modelo real descargado y su metadata. Funcionan sin variables
MLflow, credenciales ni conexión de red. Cubren el contrato de datos, fit y
transform del preprocesador con datos pequeños, carga del modelo, `/predict`,
entradas inválidas, inferencia de extremo a extremo (también con `TotalCharges`
nulo), `/health`, `/docs`, validación del hash, cortes de riesgo, identificadores
y logs. Si faltan los artefactos, hay que recuperarlos antes con DVC.
Las advertencias numéricas del entorno descritas arriba también
pueden aparecer al predecir.

Referencias: [inicio de la aplicación con lifespan](https://fastapi.tiangolo.com/advanced/events/)
y [validación estricta con Pydantic](https://docs.pydantic.dev/latest/concepts/strict_mode/).

## Ejecutar la API con Docker Compose

Se necesita Docker con Docker Compose disponible y el modelo con su metadata **antes de
construir la imagen**. Desde la raíz del proyecto, con el entorno virtual activo
y el acceso DVC configurado, ejecutar:

```bash
dvc pull
docker compose up --build -d
docker compose ps
```

El primer comando recupera `models/churn_pipeline.joblib` y
`models/churn_pipeline.metadata.json`. La construcción requiere ambos archivos.
Las credenciales se usan solamente en la computadora para DVC y
no se pasan al contenedor. No es necesario cargar las variables de MLflow para
ejecutar la API. Si hay otra API local en el puerto 8000, detenerla antes.

Compose levanta un único servicio `api`, basado en `python:3.9-slim`. Instala
`requirements-api.txt` y copia el código de la API, el pipeline local y su metadata.
`.dockerignore` limita el contexto para excluir `.env`, `.dvc`, `.git`, datos,
cachés y entornos virtuales. No se ejecuta entrenamiento dentro del contenedor.

`requirements.txt` se usa para desarrollo, entrenamiento y pruebas locales.
`requirements-api.txt` contiene solamente las dependencias de inferencia del
contenedor, sin DVC, S3, MLflow ni herramientas de pruebas. Sus versiones se
tomaron del entorno actual, incluidas NumPy, SciPy y threadpoolctl que utiliza
scikit-learn, para mantener la compatibilidad con el pipeline entrenado.

El healthcheck consulta `/health` cada 10 segundos y comprueba que el modelo
esté cargado. Esperar a que `docker compose ps` muestre `healthy`. También se
puede iniciar y esperar desde la terminal con `docker compose up --build -d --wait`.

Para consultar el estado:

```bash
curl http://localhost:8000/health
```

Debe responder con el estado, el nombre y la versión del modelo. Abrir
`http://localhost:8000/docs` y usar el ejemplo de cliente de la sección anterior
para probar `POST /predict` desde Swagger UI.

Para detener y eliminar los contenedores y la red de este Compose:

```bash
docker compose down
```

Este comando se ejecuta desde este proyecto, sin opciones para borrar imágenes
ni volúmenes. No afecta los contenedores de otros proyectos Compose.

## Monitoreo de Data Drift

`/health` y los logs ayudan a ver si el servicio responde, qué errores devuelve y
cuánto tarda. El monitoreo del modelo compara los datos que entran con una
referencia para ver si sus distribuciones cambiaron.

Para generar el reporte con Python 3.9, desde el entorno virtual del proyecto:

```bash
pip install -r requirements.txt -r requirements-monitoring.txt
dvc pull data/raw/customer_churn_historical.csv.dvc
dvc repro drift
```

La etapa usa Evidently 0.6.7. También se puede ejecutar el script directamente
con `python -m monitoring.generate_drift_report`.
Abrí `reports/drift/drift_report.html` en el navegador para explorar las
distribuciones y `reports/drift/drift_summary.json` para consultar la decisión,
la medida y el umbral por variable. El JSON presenta las métricas de Evidently
redondeadas a seis decimales y conserva sus decisiones originales.
Los dos reportes se versionan con DVC.
El script y sus dependencias quedan en Git. La imagen de inferencia instala
solo `requirements-api.txt`.

### Cómo armé el lote

Es un **lote de producción simulado con fines académicos**. Tomé 2.000 filas del
histórico como referencia, sin reemplazo, con semilla 42. De las filas restantes
seleccioné otras 2.000, también sin reemplazo, con semilla 43 y un peso de
muestreo de 4 para contratos mensuales frente a 1 para los demás contratos.
Además sumé 15 unidades a `MonthlyCharges` del lote simulado, como si hubiera
subido la tarifa mensual. Los otros valores de cada fila se conservan,
incluidos los nulos de `TotalCharges`. Comparé las 19 variables de la API,
excluyendo `customerID` y `Churn`. Los reportes muestran resultados agregados.

### Resultado e interpretación

| Variable con drift | Cambio observado en la simulación | Evidencia de Evidently |
|---|---|---|
| `Contract` | Los contratos mensuales subieron de 53,3 % a 77,4 %. | Distancia Jensen-Shannon de 0,180836, con umbral de 0,10. |
| `MonthlyCharges` | El cargo mensual promedio pasó de 68,42 a 82,58. | Distancia Wasserstein normalizada de 0,571736, con umbral de 0,10. |

Evidently marcó 2 de 19 variables (10,5 %). Su indicador global quedó sin drift
porque el umbral del conjunto es 50 %. Los cambios en el tipo de contrato y
los cargos pueden cambiar la distribución de los puntajes del modelo. Si
apareciera este patrón en datos operativos, primero investigaría si hubo un
cambio de tarifas o en la mezcla de contratos. Cuando haya etiquetas, mediría
recall, ROC-AUC y calibración, también por tipo de contrato, antes de decidir
si conviene recalibrar o reentrenar.

Los dos lotes salen del mismo histórico sintético. El incremento de tarifa
es uniforme y el ejercicio no representa una población ni un período real
de producción. El drift evidencia un cambio de distribuciones. Para establecer
si bajó el desempeño hacen falta nuevos datos con resultados de abandono.

## GitHub Actions y GHCR

El workflow **CI/CD Customer Churn** corre con PR hacia `main`, pushes a
`final-v1` y `main`, tags `v*` y ejecución manual. El job de pruebas instala
las dependencias en Python 3.9, recupera los artefactos con `dvc pull`,
ejecuta pytest y construye la imagen si los tests pasan. El acceso S3 de
DagsHub usa los secretos de GitHub Actions `DVC_ACCESS_KEY_ID` y
`DVC_SECRET_ACCESS_KEY`, disponibles solo en el paso de descarga.

Cuando se sube un tag `v*`, otro job publica la imagen construida en
`ghcr.io/deborajustiniano/customer-churn-entrega1` con el tag de versión
y `sha-<hash corto>`. Usa el `GITHUB_TOKEN` de Actions y verifica que
ambos tags apunten al mismo digest y que la etiqueta de revisión coincida
con el commit del workflow.

| Tag Git | Entrega |
|---|---|
| `entrega-1` | Proyecto Python con datos versionados y evaluación inicial. |
| `entrega-2` | MLflow, Model Registry, API, pruebas y contenedores. |
| `v1.0.0` | Versión final con trazabilidad del modelo servido, CI/CD, GHCR y drift. |

## Deployment Linux y evidencias finales

`compose.prod.yaml` recupera la imagen versionada de GHCR. En un host Linux,
seleccionar el tag y seguir los pasos de verificación del runbook.

```bash
export IMAGE_TAG=v1.0.0
docker compose -f compose.prod.yaml pull
docker compose -f compose.prod.yaml up -d --wait
```

El [runbook](docs/RUNBOOK.md) incluye una prueba de predicción, consultas de
logs, actualización y rollback. Quedan como evidencias externas ejecutar el
despliegue en un host Linux distinto del equipo de desarrollo y grabar el
video técnico de 12 a 15 minutos. El video debe mostrar una predicción en
ese host y su log correlacionado por `request_id`, además de CI/CD, GHCR y drift.
