# Customer Churn Prediction | Retain

Proyecto de portafolio de **machine learning aplicado a retención de clientes**. Un modelo estima la probabilidad de abandono durante los siguientes 30 días y explica los factores asociados al resultado. La demo web se ejecuta localmente en macOS, Windows o Linux, sin Supabase, API, registro ni suscripción.

![Resultados reproducibles en la cohorte sintética](docs/evaluacion.png)

> La tarjeta anterior está generada desde las métricas calculadas, no es una captura de pantalla de la interfaz. **Todo el dataset es sintético.** Los resultados no constituyen una validación en clientes reales.

## Capturas reales de la aplicación

![Panel de evaluación ejecutado localmente](docs/dashboard.jpg)

[Simulador de riesgo y contribuciones](docs/simulator.jpg) · [Vista móvil](docs/mobile.jpg).

## Ejecutar localmente

Con Python 3.11 o 3.12 y una terminal (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

En Windows PowerShell: `py -m venv .venv`, `& .venv\Scripts\Activate.ps1`, `python -m pip install -r requirements.txt`, `python app.py`.

Abre **http://127.0.0.1:8765**. Si el puerto está ocupado, ejecuta `python app.py --port 8766`. Las dependencias se descargan una vez; después, tanto entrenamiento como predicción funcionan sin Internet. El servidor escucha únicamente en loopback. Presiona Ctrl+C para detenerlo.

### Alternativa para Mac Apple Silicon con Docker Desktop

Con Docker Desktop instalado, no necesitas cambiar el Python 3.9 del sistema:

```bash
docker compose up --build
```

Abre el mismo enlace **http://127.0.0.1:8765**. Para apagar: `docker compose down`. La base Python 3.12 soporta ARM64, y las dependencias se instalan al construir la imagen. Dentro del contenedor el servidor escucha en su interfaz interna; Compose publica el puerto **solo en 127.0.0.1 del Mac**. La red se necesita para la descarga inicial de la imagen y dependencias; después no hay conexiones externas de la aplicación. Docker Desktop, entrenamiento, API y navegador de escritorio/móvil se verificaron con Python 3.12 en Mac Apple Silicon. Se completaron las 10 pruebas automatizadas, con un caso adicional de valor numérico excesivo dentro de las pruebas de validación.

La demo incluye:

- Panel de métricas, curva ROC, matriz de confusión y comparación contra un clasificador de referencia.
- Simulador de clientes con nueve variables editables, probabilidad y umbral de decisión.
- Explicaciones SHAP lineales interventional, agrupadas por variable, calculadas analíticamente.
- Descarga del dataset CSV y metodología integrada.
- Validación del formulario en el servidor y ausencia de JavaScript, CSS, fuentes o analítica externos.

## Arquitectura

```text
Generador reproducible (NumPy / pandas)
       │
       ▼
Datos sintéticos de 6 000 clientes
       │
       ├── 60% entrenamiento ──> Pipeline sklearn
       │                         StandardScaler + OneHotEncoder
       │                         + LogisticRegression
       ├── 20% validación ─────> Selección del umbral F1
       └── 20% prueba ─────────> Métricas independientes
                                  │
                                  ▼
                  HTTP local + interfaz HTML/CSS/JS
                                  │
                                  ├─ Métricas y CSV
                                  └─ Predicción + explicación
```

## Datos y prevención de fuga de información

El generador utiliza semilla 2027. Las columnas son ficticias y no representan ningún proveedor de telecomunicaciones. El diseño simula una instantánea al momento t0, con consultas a soporte, atrasos o interrupciones anteriores a t0. Luego se genera una etiqueta probabilística de abandono en los siguientes 30 días; dicha etiqueta no aparece en las variables predictoras. Factores latentes, ruido y algunas interacciones impiden una separación perfecta.

| Variable | Significado |
|---|---|
| `tenure_months` | Antigüedad del servicio en meses |
| `monthly_fee` | Cuota mensual simulada en soles |
| `support_tickets` | Consultas a soporte, últimos 90 días |
| `late_payments` | Pagos atrasados, últimos 6 meses |
| `outage_hours` | Horas de interrupción, últimos 90 días |
| `usage_change` | Cambio porcentual en uso, últimos 30 días |
| `contract` | Contrato mensual, anual o bianual |
| `autopay` | Pago automático sí/no |
| `service` | Fibra, cable o inalámbrica |
| `churn_next_30d` | Etiqueta binaria futura (0/1), no predictor |

La división 60/20/20 es estratificada por etiqueta. Las filas son distintas por índice. Escalador, one-hot, modelo y referencia de explicaciones se ajustan **solo con entrenamiento**. El punto de corte maximiza F1 en validación sobre 81 valores de 0,10 a 0,90. El conjunto de prueba no participa en las decisiones. La partición aleatoria es apropiada como demo sintética, pero una aplicación real requeriría una evaluación temporal, control de sesgos y detección de drift.

## Evaluación

Con 6 000 clientes simulados, 3 600 para entrenamiento, 1 200 para validación y 1 200 para prueba. Prevalencia de abandono simulada: 27,4 %. Resultados de la ejecución verificada (semilla 2027, scikit-learn 1.8.0):

| Métrica sobre prueba | Regresión logística | Baseline: prior de clase |
|---|---:|---:|
| ROC AUC ↑ | 0,770 | 0,500 |
| Average precision ↑ | 0,558 | 0,274 |
| Accuracy ↑ | 0,709 | 0,274 |
| Precisión ↑ | 0,479 | 0,274 |
| Recall ↑ | 0,678 | 1,000 |
| F1 ↑ | 0,561 | 0,430 |
| Brier ↓ | 0,163 | 0,199 |

Cada clasificador selecciona su umbral en validación con el mismo criterio F1. El prior constante obtiene un umbral que clasifica a todos como positivos; sirve como referencia de mérito discriminatorio. El modelo tiene un corte 0,28 y produce **628 VN, 243 FP, 106 FN y 223 VP** en test. El resultado no es perfecto y existe un compromiso entre falsos positivos y abandonos omitidos: una operación real elegiría el punto de corte según costos, capacidad de atención y evidencia adicional.

### Probabilidad y explicabilidad

El modelo lineal calcula el score logit `f(z) = b + βᵀz`; la probabilidad es su función sigmoide. Para el juego interventional lineal con fondo marginal de entrenamiento, el valor SHAP de una característica transformada es exactamente:

```text
φᵢ = βᵢ (zᵢ − E_train[zᵢ])
f₀ = b + βᵀ E_train[z]
f(z) = f₀ + Σ φᵢ
```

La interfaz agrupa las contribuciones one-hot del mismo campo. Se verifica numéricamente que la suma reconstruye el logit y la probabilidad. Esta explicación no requiere la librería `shap`: es la solución analítica del SHAP interventional para un score lineal. No equivale a SHAP condicional, ni las contribuciones en logit equivalen a puntos porcentuales. Los factores explican al **modelo**, no prueban causalidad. La probabilidad de referencia es sigmoide del logit esperado, no necesariamente la tasa de abandono de la población.

## Estructura

- `churn/schema.py`: contrato y validación de variables.
- `churn/data.py`: generación sintética reproducible.
- `churn/model.py`: pipeline, umbral, evaluación y explicabilidad.
- `churn/__main__.py`: exportación de datos y reporte.
- `app.py`: servidor HTTP de demo local; entrena en memoria.
- `web/`: interfaz sin dependencias externas.
- `data/synthetic_customers.csv`: cohorte ficticia de ejemplo.
- `reports/evaluation.json`: evaluación completa, puntos ROC/PR y F1 de validación.
- `docs/generate_preview.py`: tarjeta visual derivada de resultados.
- `tests/`: tests de modelo, datos, explicaciones y API.

### Reproducir y probar

```bash
python -m churn
python -m unittest discover -s tests -v
```

El primer comando regenera el CSV y reporte, sin modelos serializados ni credenciales. Los tests prueban reproducibilidad, ausencia de superposición entre conjuntos, evaluación superior al prior, umbral independiente, aditividad exacta, perfiles inválidos, dirección de riesgo, rutas HTTP, descarga CSV, predicción y controles de origen/host.

Para regenerar la tarjeta de resultados opcionalmente: `python -m pip install matplotlib`, `python docs/generate_preview.py`.

## Límites y próximos pasos

- Dataset y comportamiento simulados, sin generalización demostrada a clientes reales.
- El objetivo de 30 días está definido conceptualmente por generación probabilística, no observado longitudinalmente.
- No existe calibración externa ni evaluación por segmentos reales.
- Servidor de demostración local, no preparado para producción ni datos sensibles.

**Autor del portafolio:** Leonardo Sullón Lévano.
