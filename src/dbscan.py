"""Agrupamiento de peliculas con DBSCAN.

Ademas de las tres configuraciones, el script calcula:
- la distancia al decimo vecino, metodo estandar para escoger eps;
- la silueta de cada configuracion sobre las peliculas agrupadas;
- la estabilidad entre configuraciones con el indice ARI.

La configuracion elegida es la de mayor silueta entre las que respetan
el tope de ruido. No se elige por tener menos ruido.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from config import (
    ARCHIVO_PELICULAS,
    ARCHIVO_PELICULAS_ESCALADAS,
    CONFIGURACIONES_DBSCAN,
    ELECCION_DBSCAN,
    FEATURES_AGRUPAMIENTO,
    MAXIMO_RUIDO_DBSCAN,
    RESULTADOS_DBSCAN,
    columnas_dbscan,
    leer_csv,
    nombre_dbscan,
)


RESULTADOS_DBSCAN.mkdir(parents=True, exist_ok=True)


def graficar_distancia_vecinos(X, min_samples):
    """Grafico de la distancia al k-esimo vecino, ordenada."""
    vecinos = NearestNeighbors(n_neighbors=min_samples).fit(X)
    distancias, _ = vecinos.kneighbors(X)

    ordenadas = np.sort(distancias[:, -1])
    percentiles = np.arange(1, len(ordenadas) + 1) / len(ordenadas) * 100

    plt.figure(figsize=(9, 5))
    plt.plot(percentiles, ordenadas)

    for p in [90, 95, 99]:
        valor = float(np.percentile(ordenadas, p))
        plt.axvline(p, color="gray", linestyle="--", alpha=0.6)
        plt.axhline(valor, color="gray", linestyle="--", alpha=0.6)
        plt.text(
            p, valor, f" p{p} = {valor:.2f}",
            fontsize=8, va="bottom"
        )

    for configuracion in CONFIGURACIONES_DBSCAN:
        if configuracion["min_samples"] == min_samples:
            plt.axhline(
                configuracion["eps"],
                color="tab:red",
                linestyle=":",
                label=f"eps probado = {configuracion['eps']}"
            )

    plt.title(
        f"Distancia al vecino {min_samples} - eleccion de eps"
    )
    plt.xlabel("Porcentaje acumulado de peliculas")
    plt.ylabel(f"Distancia al vecino {min_samples}")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        RESULTADOS_DBSCAN / "grafico_distancia_vecinos.png", dpi=150
    )
    plt.close()

    print("\nDistancias al vecino", min_samples, "por percentil:")
    for p in [90, 95, 98, 99]:
        print(f"  p{p}: {float(np.percentile(ordenadas, p)):.4f}")


def main():
    print("=" * 60)
    print("ANALISIS DE AGRUPAMIENTO: DBSCAN")
    print("=" * 60)

    originales = leer_csv(ARCHIVO_PELICULAS)
    escalados = leer_csv(ARCHIVO_PELICULAS_ESCALADAS)

    if not originales["show_id"].equals(escalados["show_id"]):
        raise ValueError(
            "Los archivos no tienen el mismo orden de peliculas."
        )

    X = escalados[FEATURES_AGRUPAMIENTO]
    valores = X.to_numpy()

    print("\nPeliculas analizadas:", len(X))
    print("Variables utilizadas:", FEATURES_AGRUPAMIENTO)

    min_samples_grafico = max(
        configuracion["min_samples"]
        for configuracion in CONFIGURACIONES_DBSCAN
    )

    graficar_distancia_vecinos(valores, min_samples_grafico)

    # 1. Preparar resultados
    resultados = []
    perfiles = []
    etiquetas = originales[["show_id", "title"]].copy()
    puntos_ruido = []
    etiquetas_por_configuracion = {}

    # 2. Ejecutar configuraciones
    for configuracion in CONFIGURACIONES_DBSCAN:

        eps = configuracion["eps"]
        min_samples = configuracion["min_samples"]

        nombre = nombre_dbscan(eps, min_samples)

        print("\n" + "-" * 60)
        print(f"Configuracion: eps={eps}, min_samples={min_samples}")
        print("-" * 60)

        modelo = DBSCAN(eps=eps, min_samples=min_samples)
        grupos = modelo.fit_predict(valores)

        etiquetas_por_configuracion[nombre] = grupos

        grupos_validos = sorted(
            grupo for grupo in set(grupos) if grupo != -1
        )

        cantidad_grupos = len(grupos_validos)
        cantidad_ruido = int((grupos == -1).sum())
        cantidad_agrupada = len(grupos) - cantidad_ruido
        porcentaje_ruido = cantidad_ruido / len(grupos) * 100

        # Silueta solo sobre las peliculas agrupadas
        mascara_agrupada = grupos != -1
        silueta = np.nan

        if len(set(grupos[mascara_agrupada])) > 1:
            silueta = silhouette_score(
                valores[mascara_agrupada],
                grupos[mascara_agrupada]
            )

        print("Grupos detectados:", cantidad_grupos)
        print("Peliculas agrupadas:", cantidad_agrupada)
        print("Peliculas clasificadas como ruido:", cantidad_ruido)
        print(f"Porcentaje de ruido: {porcentaje_ruido:.2f}%")
        print(f"Silueta de las peliculas agrupadas: {silueta:.4f}")

        conteo = pd.Series(grupos).value_counts().sort_index()
        tamanos = []

        for grupo, cantidad in conteo.items():

            grupo = int(grupo)
            cantidad = int(cantidad)

            if grupo == -1:
                etiqueta_grupo = "Ruido"
            else:
                etiqueta_grupo = f"Grupo {grupo}"

            tamanos.append(f"{etiqueta_grupo}: {cantidad}")

            mascara = grupos == grupo
            datos_grupo = originales.loc[mascara, FEATURES_AGRUPAMIENTO]

            perfiles.append({
                "configuracion": nombre,
                "grupo": grupo,
                "tipo": etiqueta_grupo,
                "cantidad_peliculas": cantidad,
                "porcentaje_total": round(
                    cantidad / len(originales) * 100, 2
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

        resultados.append({
            "configuracion": nombre,
            "eps": eps,
            "min_samples": min_samples,
            "cantidad_grupos": cantidad_grupos,
            "peliculas_agrupadas": cantidad_agrupada,
            "cantidad_ruido": cantidad_ruido,
            "porcentaje_ruido": round(porcentaje_ruido, 2),
            "silueta": round(float(silueta), 4),
            "tamanos_grupos": " | ".join(tamanos)
        })

        etiquetas[nombre] = grupos

        indices_nucleo = set(modelo.core_sample_indices_)

        etiquetas[f"tipo_{nombre}"] = [
            "Ruido" if grupo == -1 else
            ("Nucleo" if indice in indices_nucleo else "Frontera")
            for indice, grupo in enumerate(grupos)
        ]

        mascara_ruido = grupos == -1

        if mascara_ruido.any():

            ruido = originales.loc[
                mascara_ruido,
                ["show_id", "title"] + FEATURES_AGRUPAMIENTO
            ].copy()

            ruido["configuracion"] = nombre
            puntos_ruido.append(ruido)

        # Grafico de cada configuracion
        plt.figure(figsize=(10, 6))

        grafico = plt.scatter(
            originales["release_year"],
            originales["duration_minutes"],
            c=grupos,
            cmap="tab10",
            s=12,
            alpha=0.55
        )

        plt.colorbar(grafico, label="Grupo (-1 = ruido)")
        plt.title(
            f"DBSCAN: eps={eps}, min_samples={min_samples}\n"
            f"Grupos: {cantidad_grupos} | Ruido: {cantidad_ruido} | "
            f"Silueta: {silueta:.4f}"
        )

        plt.xlabel("Año de lanzamiento")
        plt.ylabel("Duración (minutos)")
        plt.grid(alpha=0.2)
        plt.tight_layout()
        plt.savefig(
            RESULTADOS_DBSCAN / f"grafico_{nombre}.png", dpi=150
        )
        plt.close()

    metricas = pd.DataFrame(resultados)

    # 3. Estabilidad entre configuraciones
    print("\n" + "=" * 60)
    print("ESTABILIDAD ENTRE CONFIGURACIONES (ARI)")
    print("=" * 60)

    nombres = list(etiquetas_por_configuracion)
    matriz_ari = pd.DataFrame(
        index=nombres, columns=nombres, dtype=float
    )

    for primero in nombres:
        for segundo in nombres:
            matriz_ari.loc[primero, segundo] = round(
                adjusted_rand_score(
                    etiquetas_por_configuracion[primero],
                    etiquetas_por_configuracion[segundo]
                ),
                3
            )

    print(matriz_ari.to_string())

    matriz_ari.to_csv(RESULTADOS_DBSCAN / "estabilidad_ari.csv")

    # 4. Eleccion de la configuracion
    validas = metricas[
        metricas["porcentaje_ruido"] <= MAXIMO_RUIDO_DBSCAN
    ]

    if validas.empty:
        validas = metricas

    elegida = validas.sort_values(
        "silueta", ascending=False
    ).iloc[0]

    seleccion = pd.DataFrame([{
        "eps": float(elegida["eps"]),
        "min_samples": int(elegida["min_samples"]),
        "configuracion": elegida["configuracion"],
        "silueta": float(elegida["silueta"]),
        "porcentaje_ruido": float(elegida["porcentaje_ruido"]),
        "criterio": (
            "Mayor silueta entre las configuraciones con ruido "
            f"menor o igual a {MAXIMO_RUIDO_DBSCAN:.0f} %"
        )
    }])

    print("\n" + "=" * 60)
    print("CONFIGURACION ELEGIDA")
    print("=" * 60)
    print(seleccion.to_string(index=False))

    # 5. Guardar resultados
    metricas.to_csv(
        RESULTADOS_DBSCAN / "comparacion_dbscan.csv", index=False
    )

    seleccion.to_csv(ELECCION_DBSCAN, index=False)

    etiquetas.to_csv(
        RESULTADOS_DBSCAN / "etiquetas_dbscan.csv", index=False
    )

    perfiles_df = pd.DataFrame(perfiles)
    perfiles_df.to_csv(
        RESULTADOS_DBSCAN / "perfiles_dbscan.csv", index=False
    )

    if puntos_ruido:
        pd.concat(
            puntos_ruido, ignore_index=True
        ).to_csv(
            RESULTADOS_DBSCAN / "puntos_ruido_dbscan.csv", index=False
        )

    print("\n" + "=" * 60)
    print("COMPARACION DE CONFIGURACIONES DBSCAN")
    print("=" * 60)
    print(metricas.to_string(index=False))

    print("\n" + "=" * 60)
    print("ANALISIS DBSCAN FINALIZADO")
    print("=" * 60)
    print("Resultados guardados en:", RESULTADOS_DBSCAN)
    print("No se eliminaron peliculas ni valores atipicos.")


if __name__ == "__main__":
    main()
