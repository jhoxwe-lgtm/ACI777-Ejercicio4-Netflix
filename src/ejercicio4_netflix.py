"""Programa principal: ejecuta las etapas y muestra el resumen.

Los textos del resumen se calculan con los archivos de resultados.
No hay conclusiones escritas a mano.
"""

import subprocess
import sys

from config import (
    ARCHIVO_PROCESADO,
    CLASE_POSITIVA,
    ELECCION_DBSCAN,
    ELECCION_KMEANS,
    ETIQUETA,
    RESULTADOS_AUDITORIA,
    RESULTADOS_CLASIFICACION,
    RESULTADOS_COMPARACION,
    RESULTADOS_DBSCAN,
    RESULTADOS_KMEANS,
    ROOT,
    cargar_configuracion_elegida,
    leer_csv,
)


SCRIPTS = [
    "preparacion_datos.py",
    "auditoria.py",
    "preparacion_agrupamiento.py",
    "clasificacion.py",
    "kmeans.py",
    "dbscan.py",
    "visualizaciones.py"
]


def ejecutar_etapas():
    print("=" * 62)
    print("ACI777 | EJERCICIO 4 | ANALISIS DE NETFLIX")
    print("=" * 62)
    print("Ejecutando las etapas del proyecto...\n")

    for numero, script in enumerate(SCRIPTS, start=1):

        ruta_script = ROOT / "src" / script

        if not ruta_script.exists():
            raise FileNotFoundError(f"No se encontro el script: {ruta_script}")

        print(f"[{numero}/{len(SCRIPTS)}] {script} ... ", end="", flush=True)

        proceso = subprocess.run(
            [sys.executable, str(ruta_script)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        if proceso.returncode != 0:
            print("ERROR")
            print("\nEl programa se detuvo en:", script)

            if proceso.stdout:
                print("\nSalida del proceso:")
                print(proceso.stdout)

            if proceso.stderr:
                print("\nDetalle del error:")
                print(proceso.stderr)

            raise SystemExit(proceso.returncode)

        print("Correcto")


def resumen_datos():
    dataset = leer_csv(ARCHIVO_PROCESADO)
    validacion = leer_csv(RESULTADOS_AUDITORIA / "validacion_datos.csv")

    distribucion = dataset[ETIQUETA].value_counts()
    total = len(dataset)

    peliculas = int(distribucion.get("Movie", 0))
    series = int(distribucion.get(CLASE_POSITIVA, 0))

    print("\n1. DATOS")
    print(f"   Registros: {total:,} | Columnas: {len(dataset.columns)}")
    print(
        f"   Valores ausentes: {int(dataset.isna().sum().sum()):,} | "
        f"Duplicados: {int(dataset.duplicated().sum())}"
    )
    print(f"   Peliculas: {peliculas:,} ({peliculas / total * 100:.2f}%)")
    print(f"   Series: {series:,} ({series / total * 100:.2f}%)")

    correcciones = validacion.loc[
        validacion["control"] == "duracion_en_rating", "resultado"
    ]

    if not correcciones.empty:
        print(
            "   Filas corregidas desde el crudo: "
            f"{int(correcciones.iloc[0])}"
        )


def resumen_clasificacion():
    metricas = leer_csv(
        RESULTADOS_CLASIFICACION / "metricas_clasificacion.csv"
    )
    validacion = leer_csv(
        RESULTADOS_CLASIFICACION / "validacion_cruzada.csv"
    )
    predictores = leer_csv(
        RESULTADOS_CLASIFICACION / "comparacion_predictores.csv"
    )

    prueba = metricas[metricas["conjunto"] == "Prueba"]
    auc = metricas[metricas["conjunto"] == "Prueba (ROC-AUC)"]

    print(f"\n2. CLASIFICACION (PRUEBA, CLASE POSITIVA: {CLASE_POSITIVA})")
    print(
        "   Predictores de contenido: release_year y num_genres."
    )
    print("   Modelo                 Accuracy   Bal.Acc      F1  ROC-AUC")

    for _, fila in prueba.iterrows():

        roc = auc[auc["modelo"] == fila["modelo"]]["roc_auc"]

        print(
            f"   {fila['modelo']:<22}"
            f"{float(fila['accuracy']) * 100:>8.2f}%"
            f"{float(fila['balanced_accuracy']) * 100:>9.2f}%"
            f"{float(fila['f1']) * 100:>7.2f}%"
            f"{float(roc.iloc[0]):>9.3f}"
        )

    linea_base = leer_csv(
        RESULTADOS_CLASIFICACION / "linea_base.csv"
    ).iloc[0]

    print(
        "   Referencia: predecir siempre la clase mayoritaria da "
        f"{float(linea_base['exactitud_linea_base']) * 100:.2f}% "
        "de exactitud."
    )
    print("   Validacion cruzada de 5 pliegues:")

    for _, fila in validacion.iterrows():
        print(
            f"   - {fila['modelo']}: "
            f"F1 {fila['f1_media']:.4f} (+/- {fila['f1_desviacion']:.4f}) | "
            f"ROC-AUC {fila['roc_auc_media']:.4f}"
        )

    print("   F1 segun el conjunto de predictores:")
    for _, fila in predictores.iterrows():
        print(
            f"   - {fila['predictores']}: F1 {fila['f1_media']:.4f} | "
            f"ROC-AUC {fila['roc_auc_media']:.4f}"
        )

    director = predictores[
        predictores["predictores"] == "Solo has_director"
    ]

    if not director.empty:
        print(
            "   has_director alcanza "
            f"F1 {float(director['f1_media'].iloc[0]):.4f}: "
            "mide si el campo director esta vacio, "
            "no el tipo de contenido."
        )



def resumen_kmeans():
    metricas = leer_csv(RESULTADOS_KMEANS / "comparacion_kmeans.csv")
    seleccion = cargar_configuracion_elegida(ELECCION_KMEANS)
    perfiles = leer_csv(RESULTADOS_KMEANS / "perfiles_kmeans.csv")

    k_elegido = int(seleccion["k"])

    print("\n3. K-MEANS")
    print(
        "   Valores probados: "
        + ", ".join(str(int(k)) for k in metricas["k"])
    )
    print(
        f"   Seleccion: K={k_elegido} | "
        f"Silueta {float(seleccion['silueta_aproximada']):.4f} | "
        f"Maximo {float(seleccion['silueta_maxima']):.4f}"
    )
    print(f"   Criterio: {seleccion['criterio']}")
    print("   Perfiles (grupo: peliculas, duracion media, generos medios):")

    tabla = perfiles[perfiles["k"] == k_elegido].sort_values("cluster")

    for _, fila in tabla.iterrows():
        print(
            f"   Grupo {int(fila['cluster'])}: "
            f"{int(fila['cantidad_peliculas']):,} peliculas | "
            f"{float(fila['duracion_media']):.1f} min | "
            f"{float(fila['generos_medios']):.2f} generos"
        )


def resumen_dbscan():
    metricas = leer_csv(RESULTADOS_DBSCAN / "comparacion_dbscan.csv")
    seleccion = cargar_configuracion_elegida(ELECCION_DBSCAN)
    estabilidad = leer_csv(
        RESULTADOS_DBSCAN / "estabilidad_ari.csv", index_col=0
    )
    perfiles = leer_csv(RESULTADOS_DBSCAN / "perfiles_dbscan.csv")

    nombre = seleccion["configuracion"]

    print("\n4. DBSCAN")
    print(
        f"   Configuracion elegida: eps={float(seleccion['eps'])} | "
        f"min_samples={int(seleccion['min_samples'])}"
    )
    print(f"   Criterio: {seleccion['criterio']}")
    print("\n   Comparacion de configuraciones:")
    print("   Configuracion        Grupos   Ruido %   Silueta")

    for _, fila in metricas.iterrows():
        print(
            f"   {fila['configuracion']:<20}"
            f"{int(fila['cantidad_grupos']):>7}"
            f"{float(fila['porcentaje_ruido']):>10.2f}"
            f"{float(fila['silueta']):>10.4f}"
        )

    print("\n   Estabilidad entre configuraciones (ARI):")
    print("   " + estabilidad.round(3).to_string().replace("\n", "\n   "))

    elegida = metricas[metricas["configuracion"] == nombre].iloc[0]

    print(
        f"\n   Resultado: {int(elegida['cantidad_grupos'])} grupos | "
        f"{int(elegida['cantidad_ruido'])} peliculas como ruido "
        f"({float(elegida['porcentaje_ruido']):.2f}%)"
    )

    tabla = perfiles[perfiles["configuracion"] == nombre]

    for _, fila in tabla.sort_values("grupo").iterrows():
        etiqueta = (
            "Ruido" if int(fila["grupo"]) == -1
            else f"Grupo {int(fila['grupo'])}"
        )
        print(
            f"   {etiqueta}: {int(fila['cantidad_peliculas']):,} peliculas | "
            f"{float(fila['duracion_media']):.1f} min promedio"
        )


def resumen_comparacion():
    concordancia = leer_csv(
        RESULTADOS_COMPARACION / "ari_kmeans_dbscan.csv"
    ).iloc[0]

    print("\n5. COMPARACION ENTRE METODOS")
    print(
        "   ARI entre K-means y DBSCAN: "
        f"{float(concordancia['ari_kmeans_dbscan']):.3f}"
    )
    print(
        "   Un valor bajo indica que los metodos describen "
        "estructuras distintas."
    )

    print("\n6. GRAFICOS GENERADOS")

    for grafico in [
        "comparacion_agrupamientos.png",
        "perfiles_comparativos.png",
        "tamanos_grupos.png",
        "tipos_puntos_dbscan.png"
    ]:
        ruta = RESULTADOS_COMPARACION / grafico
        if ruta.exists():
            print(f"   - {grafico}")


def main():
    ejecutar_etapas()

    print("\n")
    print("=" * 62)
    print("RESUMEN PRINCIPAL")
    print("=" * 62)

    resumen_datos()
    resumen_clasificacion()
    resumen_kmeans()
    resumen_dbscan()
    resumen_comparacion()

    print("\n")
    print("=" * 62)
    print("PROYECTO EJECUTADO CORRECTAMENTE")
    print("=" * 62)
    print("Los resultados completos siguen guardados en la carpeta resultados/.")
    print("Esta vista muestra solo los indicadores principales.")


if __name__ == "__main__":
    main()
