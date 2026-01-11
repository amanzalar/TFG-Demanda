# Cuantificación de incertidumbre en el pronóstico de la demanda eléctrica peninsular mediante predicción conforme (TFG)

Este repositorio contiene el código fuente desarrollado para el Trabajo de Fin de Grado: **"Cuantificación de Incertidumbre en el Pronóstico de la Demanda Eléctrica Peninsular mediante Predicción Conforme"**.

## Descripción
El proyecto implementa un pipeline completo de Machine Learning para predecir la demanda eléctrica peninsular, comparando modelos puntuales (Gradient Boosting) frente a estrategias de cuantificación de incertidumbre (Conformal Prediction: CQR, EnbPI, ACI).

## Abstract
La integración de energías renovables introduce una volatilidad en el sistema eléctrico que exige superar la predicción puntual convencional. Este trabajo aborda la tarea de predicción de series temporales, estableciendo como variable destino la demanda eléctrica peninsular. Para ello, se ha construido un conjunto de datos consolidado que abarca el periodo 2015-2024, integrando registros históricos de operación (ESIOS) y variables meteorológicas con una resolución horaria.
La metodología sigue un enfoque incremental. Se establece una línea base estadística mediante modelos SARIMA, que es superada posteriormente por modelos de aprendizaje automático basados en gradient boosting (LightGBM) para estimación puntual y cuantílica. Para dotar a estas predicciones de garantías estadísticas de validez, se aplican técnicas de predicción conforme, evaluando tres estrategias: regresión cuantílica conformalizada (CQR), intervalos de predicción por ensamble (EnbPI) e inferencia conforme adaptativa (ACI).
Los resultados confirman la superioridad de los modelos de boosting frente a la estadística clásica y demuestran la necesidad de la predicción conforme para corregir los déficits de cobertura de los cuantiles brutos. El análisis concluye que EnbPI ofrece la mayor estabilidad para la planificación a medio plazo, mientras que ACI se explora como una alternativa dinámica, capaz de reaccionar ante cambios bruscos. Finalmente, el proyecto se alinea con los principios de la IA Confiable (Trustworthy AI): al transformar predicciones de "caja negra" en intervalos con garantías formales, se aporta la fiabilidad y transparencia necesarias para la toma de decisiones en infraestructuras críticas.


## Instalación
1. Clonar el repositorio.
2. Instalar dependencias: `pip install -r requirements.txt`
3. Configurar variable de entorno `ESIOS_API_KEY` en un archivo `.env`.

## Autoría
Ángela Manzanares Alarcia
Ingeniería Informática (UOC)

## Licencia
Licencia de Reconocimiento - No Comercial - Sin Obra Derivada 3.0 España de Creative Commons