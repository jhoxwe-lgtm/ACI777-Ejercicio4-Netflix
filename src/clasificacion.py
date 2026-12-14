"""Clasificacion supervisada: Movie vs TV Show.

Los modelos principales usan solo predictores de contenido y se comparan
contra la linea base de la clase mayoritaria. La validacion cruzada mide
si el resultado depende de una particion concreta. El campo director se
analiza aparte como diagnostico de completitud de datos.
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    cross_validate,
    StratifiedKFold
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from config import (
    ARCHIVO_PROCESADO,
    CLASE_POSITIVA,
    ETIQUETA,
    FEATURE_DIRECTOR,
    FEATURES_CONTENIDO,
    FOLDS_CV,
    RANDOM_STATE,
    RESULTADOS_CLASIFICACION,
    TEST_SIZE,
    leer_csv,
)


RESULTADOS_CLASIFICACION.mkdir(parents=True, exist_ok=True)

METRICAS_CV = ["accuracy", "balanced_accuracy", "f1", "roc_auc"]


def construir_modelos():
    """Devuelve los modelos con semilla fija."""
    return {
        "Regresion logistica": Pipeline([
            ("escalamiento", StandardScaler()),
            ("clasificador", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),
        "Arbol de decision": DecisionTreeClassifier(
            max_depth=5,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    }


def main():
    print("=" * 60)
    print("CLASIFICACION SUPERVISADA: NETFLIX")
    print("=" * 60)

    df = leer_csv(ARCHIVO_PROCESADO)

    print("\nDimensiones del dataset:", df.shape)

    # 1. Variables
    df["num_genres"] = df["listed_in"].str.count(",") + 1
    df["has_director"] = df["director"].notna().astype(int)

    columnas = ["show_id", "title"] + FEATURES_CONTENIDO + [ETIQUETA]

    antes = len(df)
    datos = df[columnas].dropna()
    filas_eliminadas = antes - len(datos)

    print(f"\nFilas eliminadas por valores ausentes: {filas_eliminadas}")
    print("Predictores de contenido:", FEATURES_CONTENIDO)
    print("Clase positiva:", CLASE_POSITIVA)
    print(
        "El campo director no se usa como predictor: "
        "se analiza en el diagnostico final."
    )

    X = datos[FEATURES_CONTENIDO]
    y = (datos[ETIQUETA] == CLASE_POSITIVA).astype(int)

    print("\nDistribucion de clases:")
    print(datos[ETIQUETA].value_counts())

    proporcion_positiva = y.mean()

    print(f"\nProporcion de {CLASE_POSITIVA}: {proporcion_positiva:.4f}")

    # 2. Linea base
    linea_base = 1 - proporcion_positiva

    print("\nLINEA BASE (predecir siempre la clase mayoritaria)")
    print(f"Exactitud esperada: {linea_base:.4f}")

    pd.DataFrame([{
        "clase_mayoritaria": "Movie",
        "proporcion_clase_positiva": round(proporcion_positiva, 4),
        "exactitud_linea_base": round(linea_base, 4)
    }]).to_csv(
        RESULTADOS_CLASIFICACION / "linea_base.csv", index=False
    )

    # 3. Division de entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTAMAÑO DE LOS CONJUNTOS")
    print("Entrenamiento:", len(X_train))
    print("Prueba:", len(X_test))

    # 4. Entrenamiento y evaluacion en prueba
    resultados_metricas = []
    matrices = []
    predicciones = datos.loc[X_test.index, ["show_id", "title", ETIQUETA]].copy()

    for nombre, modelo in construir_modelos().items():

        print("\n" + "-" * 60)
        print(nombre)
        print("-" * 60)

        modelo.fit(X_train, y_train)

        pred_train = modelo.predict(X_train)
        pred_test = modelo.predict(X_test)
        proba_test = modelo.predict_proba(X_test)[:, 1]

        for conjunto, reales, predichos in [
            ("Entrenamiento", y_train, pred_train),
            ("Prueba", y_test, pred_test)
        ]:

            resultados_metricas.append({
                "modelo": nombre,
                "conjunto": conjunto,
                "accuracy": accuracy_score(reales, predichos),
                "balanced_accuracy": balanced_accuracy_score(
                    reales, predichos
                ),
                "precision": precision_score(
                    reales, predichos, zero_division=0
                ),
                "recall": recall_score(
                    reales, predichos, zero_division=0
                ),
                "f1": f1_score(
                    reales, predichos, zero_division=0
                )
            })

        # ROC-AUC solo tiene sentido en prueba
        resultados_metricas.append({
            "modelo": nombre,
            "conjunto": "Prueba (ROC-AUC)",
            "accuracy": None,
            "balanced_accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "roc_auc": roc_auc_score(y_test, proba_test)
        })

        matriz = confusion_matrix(y_test, pred_test, labels=[0, 1])
        matrices.append((nombre, matriz))

        print("\nMatriz de confusion (prueba)")
        print(matriz)

        predicciones[f"prediccion_{nombre}"] = [
            CLASE_POSITIVA if p == 1 else "Movie"
            for p in pred_test
        ]

    metricas = pd.DataFrame(resultados_metricas)

    metricas.to_csv(
        RESULTADOS_CLASIFICACION / "metricas_clasificacion.csv",
        index=False
    )

    predicciones.to_csv(
        RESULTADOS_CLASIFICACION / "predicciones_clasificacion.csv",
        index=False
    )

    # 5. Validacion cruzada
    print("\n" + "=" * 60)
    print("VALIDACION CRUZADA (5 pliegues estratificados)")
    print("=" * 60)

    division_cv = StratifiedKFold(
        n_splits=FOLDS_CV,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    filas_cv = []

    for nombre, modelo in construir_modelos().items():

        puntajes = cross_validate(
            modelo,
            X,
            y,
            cv=division_cv,
            scoring=METRICAS_CV
        )

        fila = {"modelo": nombre}

        for metrica in METRICAS_CV:
            valores = puntajes[f"test_{metrica}"]
            fila[f"{metrica}_media"] = round(float(valores.mean()), 4)
            fila[f"{metrica}_desviacion"] = round(
                float(valores.std()), 4
            )

        filas_cv.append(fila)

    validacion = pd.DataFrame(filas_cv)

    print(validacion.to_string(index=False))

    validacion.to_csv(
        RESULTADOS_CLASIFICACION / "validacion_cruzada.csv",
        index=False
    )

    # 6. Diagnostico del campo director
    print("\n" + "=" * 60)
    print("DIAGNOSTICO: EL CAMPO DIRECTOR NO ES UNA VARIABLE DE CONTENIDO")
    print("=" * 60)

    tabla_director = pd.crosstab(
        df["has_director"], df[ETIQUETA], normalize="index"
    ).round(4) * 100

    print(tabla_director.to_string())
    print(
        "\nPorcentaje de cada tipo segun la presencia de director. "
        "Un valor muy distinto al 30,38 % general de series indica que "
        "el campo vacio ya contiene la respuesta."
    )

    tabla_director.to_csv(
        RESULTADOS_CLASIFICACION / "diagnostico_director.csv"
    )

    diagnostico = []

    for nombre, predictores in [
        ("Solo has_director", [FEATURE_DIRECTOR]),
        ("Solo release_year", ["release_year"]),
        ("Solo num_genres", ["num_genres"]),
        ("Contenido completo", FEATURES_CONTENIDO)
    ]:

        modelo = Pipeline([
            ("escalamiento", StandardScaler()),
            ("clasificador", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ])

        puntajes = cross_validate(
            modelo,
            df[predictores],
            (df[ETIQUETA] == CLASE_POSITIVA).astype(int),
            cv=division_cv,
            scoring=["f1", "roc_auc"]
        )

        diagnostico.append({
            "predictores": nombre,
            "f1_media": round(float(puntajes["test_f1"].mean()), 4),
            "f1_desviacion": round(float(puntajes["test_f1"].std()), 4),
            "roc_auc_media": round(
                float(puntajes["test_roc_auc"].mean()), 4
            )
        })

    diagnostico_df = pd.DataFrame(diagnostico)
    print("\nF1 por conjunto de predictores (5 pliegues):")
    print(diagnostico_df.to_string(index=False))

    diagnostico_df.to_csv(
        RESULTADOS_CLASIFICACION / "comparacion_predictores.csv",
        index=False
    )

    # 7. Matrices de confusion en archivo
    for nombre, matriz in matrices:

        archivo = (
            nombre.lower()
            .replace(" ", "_")
            .replace("ó", "o")
        )

        pd.DataFrame(
            matriz,
            index=["Real Movie", "Real TV Show"],
            columns=["Predicho Movie", "Predicho TV Show"]
        ).to_csv(
            RESULTADOS_CLASIFICACION / f"matriz_{archivo}.csv",
            index_label="real"
        )

    # 8. Graficos
    conteo = datos[ETIQUETA].value_counts()

    plt.figure(figsize=(7, 5))
    plt.bar(conteo.index, conteo.values)
    plt.title("Distribucion de clases")
    plt.xlabel("Tipo de contenido")
    plt.ylabel("Cantidad de titulos")
    plt.tight_layout()
    plt.savefig(
        RESULTADOS_CLASIFICACION / "distribucion_clases.png", dpi=150
    )
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, (nombre, matriz) in zip(axes, matrices):

        display = ConfusionMatrixDisplay(
            confusion_matrix=matriz,
            display_labels=["Movie", CLASE_POSITIVA]
        )

        display.plot(ax=ax, values_format="d", colorbar=False)
        ax.set_title(nombre)

    fig.suptitle("Matrices de confusion - Conjunto de prueba")
    plt.tight_layout()
    plt.savefig(
        RESULTADOS_CLASIFICACION / "matrices_confusion.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()

    # 9. Resultados finales
    print("\n" + "=" * 60)
    print("COMPARACION DE MODELOS")
    print("=" * 60)
    print(metricas.to_string(index=False))

    print(f"\nLinea base (clase mayoritaria): {linea_base:.4f}")
    print("\nOrden de las matrices: Movie, TV Show")
    print("TN = Movie correctamente identificada")
    print("FP = Movie identificada como TV Show")
    print("FN = TV Show identificada como Movie")
    print("TP = TV Show correctamente identificada")

    print("\n" + "=" * 60)
    print("CLASIFICACION FINALIZADA CORRECTAMENTE")
    print("=" * 60)
    print("Resultados guardados en:", RESULTADOS_CLASIFICACION)


if __name__ == "__main__":
    main()
