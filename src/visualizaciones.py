"""Visualizaciones comparativas de K-means y DBSCAN.

Lee la configuracion que eligio cada metodo; no repite valores fijos.
Tambien guarda la concordancia entre ambos metodos con el indice ARI.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import adjusted_rand_score

from config import (
    ARCHIVO_PELICULAS,
    ELECCION_DBSCAN,
    ELECCION_KMEANS,
    FEATURES_AGRUPAMIENTO,
    RESULTADOS_COMPARACION,
    RESULTADOS_DBSCAN,
    RESULTADOS_KMEANS,
    cargar_configuracion_elegida,
    columnas_dbscan,
    columnas_kmeans,
    leer_csv,
)


RESULTADOS_COMPARACION.mkdir(parents=True, exist_ok=True)

NOMBRES_VARIABLES = [
    "Año de lanzamiento",
    "Duración (minutos)",
    "Cantidad de géneros"
]


def calcular_perfil_estandarizado(originales, etiquetas):
    tabla = originales[FEATURES_AGRUPAMIENTO].copy()
    tabla["grupo"] = etiquetas

    medias = tabla.groupby("grupo")[FEATURES_AGRUPAMIENTO].mean()

    media_general = originales[FEATURES_AGRUPAMIENTO].mean()
    desviacion_general = originales[FEATURES_AGRUPAMIENTO].std(ddof=0)

    return (medias - media_general) / desviacion_general


def main():
    print("=" * 60)
    print("VISUALIZACIONES COMPARATIVAS")
    print("=" * 60)

    originales = leer_csv(ARCHIVO_PELICULAS)
    kmeans = leer_csv(RESULTADOS_KMEANS / "etiquetas_kmeans.csv")
    dbscan = leer_csv(RESULTADOS_DBSCAN / "etiquetas_dbscan.csv")

    if not originales["show_id"].equals(kmeans["show_id"]):
        raise ValueError("Los registros de K-means no coinciden.")

    if not originales["show_id"].equals(dbscan["show_id"]):
        raise ValueError("Los registros de DBSCAN no coinciden.")

    # 1. Configuraciones elegidas por cada metodo
    seleccion_kmeans = cargar_configuracion_elegida(ELECCION_KMEANS)
    seleccion_dbscan = cargar_configuracion_elegida(ELECCION_DBSCAN)

    k_elegido = int(seleccion_kmeans["k"])
    eps_elegido = float(seleccion_dbscan["eps"])
    min_samples_elegido = int(seleccion_dbscan["min_samples"])

    columna_kmeans = columnas_kmeans(k_elegido)
    columna_dbscan, columna_tipo = columnas_dbscan(
        eps_elegido, min_samples_elegido
    )

    for columna in [columna_kmeans]:
        if columna not in kmeans.columns:
            raise ValueError(f"No se encontro la columna {columna}")

    for columna in [columna_dbscan, columna_tipo]:
        if columna not in dbscan.columns:
            raise ValueError(
                f"No se encontro {columna}. "
                "Ejecuta nuevamente src/dbscan.py"
            )

    etiquetas_kmeans = kmeans[columna_kmeans].to_numpy()
    etiquetas_dbscan = dbscan[columna_dbscan].to_numpy()
    tipos_dbscan = dbscan[columna_tipo].to_numpy()

    titulo_kmeans = f"K-means: K={k_elegido}"
    titulo_dbscan = (
        f"DBSCAN: eps={eps_elegido}, min_samples={min_samples_elegido}"
    )

    grupos_kmeans = len(set(etiquetas_kmeans))
    grupos_dbscan = len(set(etiquetas_dbscan) - {-1})

    print("\nPeliculas analizadas:", len(originales))
    print(f"K-means elegido: K={k_elegido} ({grupos_kmeans} grupos)")
    print(
        f"DBSCAN elegido: eps={eps_elegido}, "
        f"min_samples={min_samples_elegido} ({grupos_dbscan} grupos)"
    )

    # 2. Concordancia entre metodos
    ari = adjusted_rand_score(etiquetas_kmeans, etiquetas_dbscan)

    concordancia = pd.DataFrame([{
        "kmeans_k": k_elegido,
        "dbscan_eps": eps_elegido,
        "dbscan_min_samples": min_samples_elegido,
        "ari_kmeans_dbscan": round(float(ari), 3)
    }])

    print(f"\nARI entre K-means y DBSCAN: {ari:.3f}")
    print(
        "Valores cercanos a 0 indican agrupamientos distintos; "
        "cercanos a 1, agrupamientos casi iguales."
    )

    concordancia.to_csv(
        RESULTADOS_COMPARACION / "ari_kmeans_dbscan.csv", index=False
    )

    # 3. Tabla comparativa de perfiles
    perfiles = []

    for metodo, etiquetas in [
        ("K-means", etiquetas_kmeans),
        ("DBSCAN", etiquetas_dbscan)
    ]:

        for grupo in sorted(np.unique(etiquetas)):

            mascara = etiquetas == grupo
            datos_grupo = originales.loc[mascara]

            nombre_grupo = (
                "Ruido" if grupo == -1 else f"Grupo {grupo}"
            )

            perfiles.append({
                "metodo": metodo,
                "grupo": nombre_grupo,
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
                )
            })

    perfiles_df = pd.DataFrame(perfiles)
    perfiles_df.to_csv(
        RESULTADOS_COMPARACION / "perfiles_comparados.csv", index=False
    )

    # 4. Grafico comparativo de agrupamientos
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    grupos_k = sorted(np.unique(etiquetas_kmeans))
    colores_k = plt.get_cmap("tab10", len(grupos_k))

    for posicion, grupo in enumerate(grupos_k):

        mascara = etiquetas_kmeans == grupo

        axes[0].scatter(
            originales.loc[mascara, "release_year"],
            originales.loc[mascara, "duration_minutes"],
            color=colores_k(posicion),
            s=13,
            alpha=0.55,
            label=f"Grupo {grupo} ({mascara.sum()})"
        )

    axes[0].set_title(titulo_kmeans)
    axes[0].set_xlabel("Año de lanzamiento")
    axes[0].set_ylabel("Duración (minutos)")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.2)

    grupos_d = sorted(np.unique(etiquetas_dbscan))
    colores_d = plt.get_cmap("tab10", max(1, len(grupos_d) - 1))

    axes[1].scatter(
        originales.loc[etiquetas_dbscan == -1, "release_year"],
        originales.loc[etiquetas_dbscan == -1, "duration_minutes"],
        color="gray",
        s=15,
        alpha=0.65,
        label=f"Ruido ({(etiquetas_dbscan == -1).sum()})"
    )

    for posicion, grupo in enumerate(
        [g for g in grupos_d if g != -1]
    ):

        mascara = etiquetas_dbscan == grupo

        axes[1].scatter(
            originales.loc[mascara, "release_year"],
            originales.loc[mascara, "duration_minutes"],
            color=colores_d(posicion),
            s=13,
            alpha=0.55,
            label=f"Grupo {grupo} ({mascara.sum()})"
        )

    axes[1].set_title(titulo_dbscan)
    axes[1].set_xlabel("Año de lanzamiento")
    axes[1].set_ylabel("Duración (minutos)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)

    fig.suptitle(
        f"Comparación visual de agrupamientos Netflix (ARI = {ari:.3f})",
        fontsize=14
    )

    plt.tight_layout()
    plt.savefig(
        RESULTADOS_COMPARACION / "comparacion_agrupamientos.png",
        dpi=180,
        bbox_inches="tight"
    )
    plt.close()

    # 5. Perfiles estandarizados
    perfil_kmeans = calcular_perfil_estandarizado(
        originales, etiquetas_kmeans
    )
    perfil_dbscan = calcular_perfil_estandarizado(
        originales, etiquetas_dbscan
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    for ax, perfil, titulo in [
        (axes[0], perfil_kmeans, f"{titulo_kmeans} ({grupos_kmeans} grupos)"),
        (axes[1], perfil_dbscan, f"{titulo_dbscan} ({grupos_dbscan} grupos + ruido)")
    ]:

        imagen = ax.imshow(
            perfil.values,
            aspect="auto",
            cmap="coolwarm",
            vmin=-2,
            vmax=2
        )

        ax.set_title(titulo)
        ax.set_xticks(range(len(NOMBRES_VARIABLES)))
        ax.set_xticklabels(
            NOMBRES_VARIABLES, rotation=25, ha="right"
        )

        etiquetas_y = [
            "Ruido" if grupo == -1 else f"Grupo {grupo}"
            for grupo in perfil.index
        ]

        ax.set_yticks(range(len(etiquetas_y)))
        ax.set_yticklabels(etiquetas_y)
        ax.set_ylabel("Agrupamiento")

    fig.colorbar(
        imagen,
        ax=axes,
        label="Desviación respecto al promedio general"
    )

    fig.suptitle(
        "Perfiles comparativos de los agrupamientos",
        fontsize=14
    )

    plt.savefig(
        RESULTADOS_COMPARACION / "perfiles_comparativos.png",
        dpi=180,
        bbox_inches="tight"
    )
    plt.close()

    # 6. Tamano de los grupos
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, etiquetas, titulo in [
        (axes[0], etiquetas_kmeans, titulo_kmeans),
        (axes[1], etiquetas_dbscan, titulo_dbscan)
    ]:

        conteo = pd.Series(etiquetas).value_counts().sort_index()

        nombres = [
            "Ruido" if grupo == -1 else f"Grupo {grupo}"
            for grupo in conteo.index
        ]

        barras = ax.bar(nombres, conteo.values)

        ax.set_title(titulo)
        ax.set_ylabel("Cantidad de películas")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.2)

        for barra, cantidad in zip(barras, conteo.values):

            ax.text(
                barra.get_x() + barra.get_width() / 2,
                barra.get_height(),
                str(cantidad),
                ha="center",
                va="bottom",
                fontsize=8
            )

    fig.suptitle("Tamaño de los grupos identificados")
    plt.tight_layout()
    plt.savefig(
        RESULTADOS_COMPARACION / "tamanos_grupos.png",
        dpi=180,
        bbox_inches="tight"
    )
    plt.close()

    # 7. Tipos de puntos en DBSCAN
    conteo_tipos = pd.Series(tipos_dbscan).value_counts()

    orden = [
        tipo for tipo in ["Nucleo", "Frontera", "Ruido"]
        if tipo in conteo_tipos.index
    ]

    conteo_tipos = conteo_tipos.reindex(orden)

    fig, ax = plt.subplots(figsize=(8, 5))

    barras = ax.bar(conteo_tipos.index, conteo_tipos.values)

    ax.set_title(f"Clasificación de puntos en DBSCAN ({titulo_dbscan})")
    ax.set_ylabel("Cantidad de películas")
    ax.grid(axis="y", alpha=0.2)

    for barra, cantidad in zip(barras, conteo_tipos.values):

        ax.text(
            barra.get_x() + barra.get_width() / 2,
            barra.get_height(),
            str(cantidad),
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(
        RESULTADOS_COMPARACION / "tipos_puntos_dbscan.png",
        dpi=180,
        bbox_inches="tight"
    )
    plt.close()

    # 8. Resumen
    print("\n" + "=" * 60)
    print("PERFILES COMPARADOS")
    print("=" * 60)
    print(perfiles_df.to_string(index=False))

    print("\nDISTRIBUCION DE PUNTOS DBSCAN")
    print(conteo_tipos.to_string())

    print("\nArchivos guardados en:", RESULTADOS_COMPARACION)
    print("\nVISUALIZACIONES FINALIZADAS CORRECTAMENTE")


if __name__ == "__main__":
    main()
