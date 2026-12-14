"""Agrupamiento de peliculas con K-means.

Recorre todo el rango de K, informa la curva completa de inercia y
silueta, y elige el K mas pequeno cuya silueta queda a menos de un 1 %
del maximo observado.
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from config import (
    ARCHIVO_PELICULAS,
    ARCHIVO_PELICULAS_ESCALADAS,
    ELECCION_KMEANS,
    FEATURES_AGRUPAMIENTO,
    MAX_ITER_KMEANS,
    N_INIT_KMEANS,
    RANDOM_STATE,
    RESULTADOS_KMEANS,
    TAMANO_MUESTRA_SILUETA,
    TOLERANCIA_SILUETA_K,
    VALORES_K,
    columnas_kmeans,
    leer_csv,
)


RESULTADOS_KMEANS.mkdir(parents=True, exist_ok=True)


def elegir_k(metricas):
    """K mas pequeno cuya silueta esta a menos de 1 % del maximo."""
    maximo = metricas["silueta_aproximada"].max()
    umbral = maximo * (1 - TOLERANCIA_SILUETA_K)

    candidatos = metricas[
        metricas["silueta_aproximada"] >= umbral
    ]

    return candidatos.sort_values("k").iloc[0]


def main():
    print("=" * 60)
    print("ANALISIS DE AGRUPAMIENTO: K-MEANS")
    print("=" * 60)

    originales = leer_csv(ARCHIVO_PELICULAS)
    escalados = leer_csv(ARCHIVO_PELICULAS_ESCALADAS)

    if not originales["show_id"].equals(escalados["show_id"]):
        raise ValueError("Los archivos no tienen el mismo orden de peliculas.")

    X = escalados[FEATURES_AGRUPAMIENTO]

    print("\nPeliculas analizadas:", len(X))
    print("Variables utilizadas:", FEATURES_AGRUPAMIENTO)
    print("Valores de K:", VALORES_K)

    # 1. Entrenar y evaluar cada K
    resultados = []
    etiquetas = originales[["show_id", "title"]].copy()
    perfiles = []

    for k in VALORES_K:

        print(f"\nEvaluando K = {k}...")

        modelo = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=N_INIT_KMEANS,
            max_iter=MAX_ITER_KMEANS
        )

        grupos = modelo.fit_predict(X)

        silueta = silhouette_score(
            X,
            grupos,
            sample_size=min(TAMANO_MUESTRA_SILUETA, len(X)),
            random_state=RANDOM_STATE
        )

        resultados.append({
            "k": k,
            "inercia": modelo.inertia_,
            "silueta_aproximada": silueta
        })

        etiquetas[columnas_kmeans(k)] = grupos

        datos_perfil = originales[FEATURES_AGRUPAMIENTO].copy()
        datos_perfil["cluster"] = grupos

        for grupo, datos_grupo in datos_perfil.groupby("cluster"):

            perfiles.append({
                "k": k,
                "cluster": grupo,
                "cantidad_peliculas": len(datos_grupo),
                "porcentaje": round(
                    len(datos_grupo) / len(originales) * 100, 2
                ),
                "anio_medio": round(
                    datos_grupo["release_year"].mean(), 2
                ),
                "duracion_media": round(
                    datos_grupo["duration_minutes"].mean(), 2
                ),
                "generos_medios": round(
                    datos_grupo["num_genres"].mean(), 2
                ),
                "duracion_mediana": round(
                    datos_grupo["duration_minutes"].median(), 2
                )
            })

    metricas = pd.DataFrame(resultados)

    # 2. Eleccion de K y guardado
    elegido = elegir_k(metricas)
    k_elegido = int(elegido["k"])
    maximo = metricas["silueta_aproximada"].max()

    seleccion = pd.DataFrame([{
        "k": k_elegido,
        "silueta_aproximada": round(float(elegido["silueta_aproximada"]), 4),
        "silueta_maxima": round(float(maximo), 4),
        "criterio": (
            "K mas pequeno con silueta a menos de "
            f"{TOLERANCIA_SILUETA_K * 100:.0f} % del maximo"
        )
    }])

    print("\n" + "=" * 60)
    print("SELECCION DE K")
    print("=" * 60)
    print(seleccion.to_string(index=False))
    print(
        f"La silueta varia entre {metricas['silueta_aproximada'].min():.4f} "
        f"y {maximo:.4f} en el rango probado. "
        "No hay un maximo unico y aislado."
    )

    metricas.to_csv(
        RESULTADOS_KMEANS / "comparacion_kmeans.csv", index=False
    )

    seleccion.to_csv(ELECCION_KMEANS, index=False)

    etiquetas.to_csv(
        RESULTADOS_KMEANS / "etiquetas_kmeans.csv", index=False
    )

    perfiles_df = pd.DataFrame(perfiles)
    perfiles_df.to_csv(
        RESULTADOS_KMEANS / "perfiles_kmeans.csv", index=False
    )

    # 3. Graficos
    plt.figure(figsize=(8, 5))
    plt.plot(metricas["k"], metricas["inercia"], marker="o")
    plt.title("Metodo del codo - K-means")
    plt.xlabel("Cantidad de grupos (K)")
    plt.ylabel("Inercia")
    plt.xticks(VALORES_K)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTADOS_KMEANS / "grafico_inercia.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        metricas["k"],
        metricas["silueta_aproximada"],
        marker="o"
    )
    plt.axhline(
        maximo * (1 - TOLERANCIA_SILUETA_K),
        color="gray",
        linestyle="--",
        label=f"Umbral = {TOLERANCIA_SILUETA_K * 100:.0f} % bajo el maximo"
    )
    plt.axvline(k_elegido, color="tab:red", linestyle=":")
    plt.title("Coeficiente de silueta - K-means")
    plt.xlabel("Cantidad de grupos (K)")
    plt.ylabel("Silueta aproximada")
    plt.xticks(VALORES_K)
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTADOS_KMEANS / "grafico_silueta.png", dpi=150)
    plt.close()

    # 4. Resumen en consola
    print("\n" + "=" * 60)
    print("CURVA COMPLETA")
    print("=" * 60)
    print(metricas.round(4).to_string(index=False))

    print(f"\nPerfiles con K = {k_elegido}")
    print(
        perfiles_df[perfiles_df["k"] == k_elegido]
        .to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("ANALISIS K-MEANS FINALIZADO")
    print("=" * 60)
    print("Archivos guardados en:", RESULTADOS_KMEANS)
    print("No se modificaron los datasets originales.")


if __name__ == "__main__":
    main()
