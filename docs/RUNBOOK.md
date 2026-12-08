# Runbook de la API de Customer Churn

## Preparar el host

Usar un host Ubuntu/Linux `x86_64` con salida a GHCR y el puerto 8000 disponible.
La imagen publicada por CI se construye en Linux AMD64. Instalar Docker Engine y
el plugin Docker Compose v2 siguiendo la guía oficial de Docker. En el host,
verificar el daemon y Compose con estos comandos. [Instalación en Ubuntu](https://docs.docker.com/engine/install/ubuntu/)

```bash
docker info
docker compose version
uname -m
```

Copiar al host `compose.prod.yaml` desde la versión que se va a desplegar. Si el
paquete requiere autenticación, usar una cuenta con acceso al paquete y un token
clásico con `read:packages`. El comando pide la credencial de forma interactiva.
[Autenticación en GHCR](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry#authenticating-to-the-container-registry)

```bash
docker login ghcr.io --username TU_USUARIO
```

## Levantar y consultar

```bash
export IMAGE_TAG=v1.0.0
docker compose -f compose.prod.yaml pull
docker compose -f compose.prod.yaml up -d --wait
docker compose -f compose.prod.yaml ps
docker compose -f compose.prod.yaml logs --tail=50 api
curl -fsS http://localhost:8000/health
curl -fsS -o /dev/null -w '%{http_code}\n' http://localhost:8000/docs
```

`/health` debe devolver `status: "ok"`, `model_loaded: true`, `model_name:
"customer-churn"` y `model_version: "4"` para `v1.0.0`. Swagger está en
`http://localhost:8000/docs` desde el host.

Enviar una predicción de prueba con un cliente sintético:

```bash
curl -i http://localhost:8000/predict \
  -H 'Content-Type: application/json' --data-binary @- <<'JSON'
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
JSON
```

## Diagnóstico

- **Servicio caído.** Revisar `docker compose -f compose.prod.yaml ps` y los
  logs de inicio. Si el contenedor está sano y el cliente no conecta, comprobar
  el puerto publicado y el acceso de red al host.
- **Errores HTTP.** Un 422 indica que hay que revisar el cuerpo contra Swagger.
  Ante un 500, buscar el evento del servidor por el UUID devuelto en
  `X-Request-ID`. Ese UUID también figura como `request_id` en la predicción.
- **Latencia.** Usar `docker compose -f compose.prod.yaml logs -f api` y comparar
  `latency_ms` de varias solicitudes del mismo endpoint y versión. Revisar
  también `status_code` para distinguir solicitudes correctas de errores.

```bash
docker compose -f compose.prod.yaml logs api | grep -F 'UUID_DE_LA_RESPUESTA'
```

## Actualizar, volver a una versión anterior o detener

Guardar el tag activo antes de actualizar. Seleccionar el nuevo tag publicado,
descargarlo y comprobar salud y predicción con los comandos anteriores.

```bash
PREVIOUS_IMAGE_TAG="$IMAGE_TAG"
export IMAGE_TAG=VERSION_PUBLICADA
docker compose -f compose.prod.yaml pull
docker compose -f compose.prod.yaml up -d --wait
curl -fsS http://localhost:8000/health
```

Para volver a la versión anterior en la misma sesión, usar el tag guardado.
También se puede fijar directamente un tag ya publicado, como `v1.0.0`.

```bash
export IMAGE_TAG="$PREVIOUS_IMAGE_TAG"
docker compose -f compose.prod.yaml pull
docker compose -f compose.prod.yaml up -d --wait
curl -fsS http://localhost:8000/health
```

Para detener los contenedores de este Compose:

```bash
docker compose -f compose.prod.yaml down
```

Para la presentación queda ejecutar el procedimiento en un host Linux
distinto del entorno de desarrollo y registrar la versión de imagen, el
estado del contenedor, una predicción real y su línea de log.
