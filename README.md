# ACI777 · Análisis del catálogo de Netflix

Análisis de datos del catálogo de **Netflix Movies and TV Shows** con Python: clasificación supervisada (película o serie) y agrupamiento no supervisado (perfiles de películas).

Proyecto de la asignatura **ACI777 – Análisis de Datos**, Universidad de Las Américas.

**Resultado principal:** con las variables disponibles, el tipo de contenido casi no se puede predecir. El clasificador alcanza F1 ≈ 0,50, por debajo de la línea base. El proyecto lo documenta en lugar de ocultarlo.

---

## Contenido

- [Inicio rápido](#inicio-rápido)
- [Qué hace el programa](#qué-hace-el-programa)
- [Resultados](#resultados)
- [Dataset y limpieza](#dataset-y-limpieza)
- [Métodos](#métodos)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Reproducibilidad](#reproducibilidad)
- [Glosario](#glosario)
- [Límites del análisis](#límites-del-análisis)

---

## Inicio rápido

```bash
git clone https://github.com/jhoxwe-lgtm/ACI777-Ejercicio4-Netflix.git
cd ACI777-Ejercicio4-Netflix

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python src/ejercicio4_netflix.py
```

Al terminar aparece `PROYECTO EJECUTADO CORRECTAMENTE`. El pipeline completo tarda unos 23 segundos y escribe todo en `resultados/`.

También puedes ejecutar una etapa sola:

```bash
python src/clasificacion.py
python src/kmeans.py
```

---

## Qué hace el programa

El programa principal ejecuta siete etapas en orden:

| # | Etapa | Script | Qué produce |
|---:|---|---|---|
| 1 | Preparación del dato | `preparacion_datos.py` | Dataset procesado desde el archivo crudo |
| 2 | Auditoría | `auditoria.py` | Tipos, ausentes, duplicados, rangos |
| 3 | Variables de agrupamiento | `preparacion_agrupamiento.py` | Datos de películas y versión escalada |
| 4 | Clasificación | `clasificacion.py` | Métricas, matrices, validación cruzada |
| 5 | K-means | `kmeans.py` | Curva de K y grupos elegidos |
| 6 | DBSCAN | `dbscan.py` | Configuraciones, estabilidad y grupos |
| 7 | Visualizaciones | `visualizaciones.py` | Gráficos comparativos |

Cada etapa valida sus entradas y se detiene con un mensaje claro si falta algo.

---

## Resultados

### Clasificación (película o serie)

Predictores: año de lanzamiento y cantidad de géneros. Clase positiva: `TV Show`. Partición 80/20 estratificada y validación cruzada de 5 pliegues.

| Modelo | Exactitud | Bal. accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Regresión logística | 56,36 % | 60,02 % | 38,01 % | 69,35 % | 49,11 % | 0,643 |
| Árbol de decisión | 58,91 % | 60,80 % | 39,39 % | 65,61 % | 49,23 % | 0,654 |
| Línea base (siempre *Movie*) | 69,62 % | 50,00 % | — | — | 0,00 | 0,500 |

Validación cruzada: F1 0,5033 (± 0,0141) en regresión logística y 0,4985 (± 0,0058) en árbol.

**Lectura:** el modelo encuentra cerca del 65–69 % de las series, pero genera muchos falsos positivos. La exactitud queda bajo la línea base porque la mayoría del catálogo son películas. Un modelo que siempre responde *Movie* acierta más, pero no sirve para nada.

![Matrices de confusión de los dos modelos](resultados/clasificacion/matrices_confusion.png)

*Matrices de confusión en el conjunto de prueba. La fila es el tipo real y la columna, el tipo predicho.*

### K-means (perfiles de películas)

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Silueta | 0,3254 | 0,3554 | 0,3529 | 0,3548 | 0,4019 | **0,4110** | 0,4097 | 0,3976 | 0,4121 |

Configuración elegida: **K=7**. Criterio: el K más pequeño con silueta a menos del 1 % del máximo.

![Curva de silueta de K-means](resultados/kmeans/grafico_silueta.png)

*Silueta de K=2 a K=10. La línea gris es el umbral del 1 % bajo el máximo y la línea roja marca el K elegido.*

### DBSCAN (grupos por densidad)

| `eps` | `min_samples` | Grupos | Ruido | Ruido % | Silueta |
|---|---:|---:|---:|---:|---:|
| 0,3 | 5 | 6 | 199 | 3,25 % | 0,3147 |
| 0,4 | 10 | 3 | 204 | 3,33 % | **0,3370** |
| 0,5 | 10 | 3 | 125 | 2,04 % | 0,3257 |

Configuración elegida: **eps=0,4 y min_samples=10**. Criterio: mayor silueta con ruido menor o igual al 10 %.

Las tres configuraciones coinciden casi por completo (ARI entre 0,978 y 0,987). El acuerdo entre K-means y DBSCAN es ARI = 0,579: describen estructuras distintas.

![Agrupamientos de K-means y DBSCAN](resultados/comparacion/comparacion_agrupamientos.png)

*Cada punto es una película, ubicada por año y duración. A la izquierda, los 7 grupos de K-means; a la derecha, los 3 grupos y el ruido de DBSCAN.*

---

## Dataset y limpieza

| Archivo | Contenido |
|---|---|
| `data/raw/netflix_titles.csv` | Archivo original, sin cambios |
| `data/processed/netflix_titles_preparado.csv` | Archivo de trabajo, generado por el script |

El catálogo tiene **8.807 títulos y 12 columnas**:

| Tipo | Títulos | Porcentaje |
|---|---:|---:|
| Películas | 6.131 | 69,62 % |
| Series | 2.676 | 30,38 % |

### Qué hace `preparacion_datos.py`

| Paso | Resultado |
|---|---:|
| Filas con la duración en la columna `rating` (corregidas) | 3 |
| Celdas de texto con espacios externos limpiados | 89 |
| Fechas convertidas a formato ISO | 8.797 |
| Tipos de contenido inválidos | 0 |
| Años no numéricos | 0 |
| Duraciones con formato inesperado | 0 |
| `show_id` duplicados | 0 |

Las 3 filas corregidas son las de Louis C.K. En el archivo original el valor `74 min` está en la columna `rating` y `duration` queda vacío. El script mueve el valor a su columna. El detalle está en `resultados/auditoria/correcciones_aplicadas.csv`.

El archivo procesado se escribe en UTF-8 **sin BOM**. Antes se editaba a mano; ahora se reconstruye desde el original.

Los valores fuera de rango se buscan con límites de dominio: año entre 1900 y el año actual, duración entre 1 y 600 minutos. Se detectaron 0 casos. El método IQR se informa solo para la duración, porque en el año y en la cantidad de géneros marcaría valores válidos.

---

## Métodos

### Clasificación supervisada

- **Modelos:** regresión logística con `StandardScaler` en un `Pipeline`, y árbol de decisión con profundidad 5.
- **Predictores:** `release_year` y `num_genres`.
- **Ajuste de clases:** `class_weight="balanced"`. Sin este ajuste la probabilidad nunca cruza el umbral 0,5 y el modelo siempre responde *Movie*.
- **Variable excluida:** `duration`. Su formato (`90 min` frente a `2 Seasons`) revela el tipo.

**Por qué no se usa `director`:** la variable `has_director` (hay director: sí o no) alcanza F1 0,9213 por sí sola. Pero no describe el contenido: describe si el campo está vacío. Y los vacíos siguen un patrón.

| `has_director` | Movie | TV Show |
|---|---:|---:|
| 0 (sin director) | 7,14 % | 92,86 % |
| 1 (con director) | 96,27 % | 3,73 % |

El campo falta en 2.634 títulos y el 92,9 % de ellos son series. Usarlo sería una fuga de información: el modelo aprendería a detectar campos vacíos, no tipos de contenido. El programa lo analiza aparte como diagnóstico.

### K-means

Se aplica solo a las películas, con año, duración y cantidad de géneros escalados. La silueta se calcula sobre una muestra reproducible de 2.000 registros y la inercia con todos.

Los grupos se separan sobre todo por cantidad de géneros y por duración. Con K=7, dos grupos son pequeños (197 y 421 películas) y su interpretación es débil.

### DBSCAN

Trabaja con la misma matriz escalada. El script genera además el gráfico de **distancia al décimo vecino**, que es el método estándar para escoger `eps`. Los percentiles son p90 = 0,31, p95 = 0,41, p98 = 0,72 y p99 = 1,03, así que los valores probados cubren el rango razonable.

![Distancia al décimo vecino](resultados/dbscan/grafico_distancia_vecinos.png)

*Distancia al décimo vecino ordenada. Las líneas rojas punteadas son los `eps` probados y el salto de la curva marca la zona de densidad baja.*

Los puntos de ruido no pertenecen a una región densa. No son errores.

---

## Estructura del proyecto

```text
ACI777-Ejercicio4-Netflix/
│
├── data/
│   ├── raw/
│   │   └── netflix_titles.csv
│   └── processed/
│       ├── netflix_titles_preparado.csv
│       ├── peliculas_agrupamiento.csv
│       └── peliculas_agrupamiento_escalado.csv
│
├── src/
│   ├── config.py                   # rutas, variables, semillas, parámetros
│   ├── preparacion_datos.py        # crudo -> procesado, con validaciones
│   ├── auditoria.py                # revisión del dataset
│   ├── preparacion_agrupamiento.py # variables y escalamiento
│   ├── clasificacion.py            # modelos supervisados
│   ├── kmeans.py                   # agrupamiento por centroides
│   ├── dbscan.py                   # agrupamiento por densidad
│   ├── visualizaciones.py          # gráficos comparativos
│   └── ejercicio4_netflix.py       # programa principal
│
├── resultados/
│   ├── auditoria/
│   ├── agrupamiento/
│   ├── clasificacion/
│   ├── kmeans/
│   ├── dbscan/
│   └── comparacion/
│
├── requirements.txt
├── .gitignore
└── README.md
```

Todos los parámetros comunes viven en `src/config.py`. Un cambio se hace en un solo archivo.

### Tecnologías

| Herramienta | Versión |
|---|---|
| Python | 3.14 |
| pandas | 3.1.1 |
| NumPy | 2.5.5 |
| Matplotlib | 3.11.2 |
| scikit-learn | 1.9.1 |

---

## Reproducibilidad

- Las versiones están fijadas en `requirements.txt`.
- El dataset procesado se genera desde el original; no se edita a mano.
- Particiones, modelos y muestras usan semillas fijas (`random_state=42`).
- Dos ejecuciones seguidas producen archivos idénticos.
- Los resultados se versionan a propósito, para revisar el informe junto con los números.

Cada método deja su elección en un archivo, para poder auditarla:

| Archivo | Contenido |
|---|---|
| `resultados/kmeans/configuracion_elegida.csv` | K elegido y criterio |
| `resultados/dbscan/configuracion_elegida.csv` | `eps`, `min_samples` y criterio |
| `resultados/clasificacion/validacion_cruzada.csv` | F1 y ROC-AUC por pliegue |
| `resultados/clasificacion/comparacion_predictores.csv` | F1 de cada conjunto de variables |
| `resultados/dbscan/estabilidad_ari.csv` | Acuerdo entre configuraciones |
| `resultados/comparacion/ari_kmeans_dbscan.csv` | Acuerdo entre métodos |

---

## Glosario

| Término | Significado |
|---|---|
| **Exactitud** | Proporción de predicciones correctas sobre el total. |
| **Balanced accuracy** | Promedio de la exactitud de cada clase. Sirve con clases desbalanceadas. |
| **Precision** | De los títulos marcados como serie, qué proporción era serie. |
| **Recall** | De las series reales, qué proporción encontró el modelo. |
| **F1** | Media armónica de precision y recall. |
| **ROC-AUC** | Capacidad de ordenar series sobre películas sin fijar un umbral. 0,5 es azar. |
| **Silueta** | Qué tan cerca está cada punto de su grupo comparado con el grupo vecino. Va de -1 a 1; más alto es mejor. |
| **Inercia** | Suma de distancias al centro del grupo. Baja cuando aumentan los grupos. |
| **ARI** | Acuerdo entre dos agrupamientos, corregido por azar. 0 es acuerdo nulo; 1, acuerdo total. |
| **Ruido (DBSCAN)** | Punto que no pertenece a ninguna región densa. |
| **BOM** | Marca invisible al inicio de un archivo de texto. Puede romper lectores de CSV. |

---

## Límites del análisis

- El tipo de contenido depende de algo que estas variables no miden: el formato del contenido, no su año ni sus géneros.
- Los grupos describen patrones encontrados por el algoritmo; no son clases verdaderas.
- K-means necesita la cantidad de grupos de antemano.
- DBSCAN depende de `eps` y `min_samples`. Aquí la elección está declarada y su estabilidad medida.
- Los resultados describen este catálogo y no permiten establecer relaciones causales.

---

**Asignatura:** ACI777 – Análisis de Datos  
**Institución:** Universidad de Las Américas  
**Proyecto:** Clasificación y agrupamiento aplicado al catálogo de Netflix.
