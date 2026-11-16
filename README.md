# Análisis de Runaway Electrons en el Tokamak GOLEM

Este es un repositorio desarrollado para mi tesis de pregrado contextualizada en el tokamak GOLEM (CTU en Praga). El proyecto implementa un flujo de trabajo en Python que nos permite descargar, procesar, calibrar y visualizar señales de rayos X duros (HXR) junto con otros diagnósticos macroscópicos del tokamak. Se pueden realizar estudios detallados shot a shot y estudios para comparaciones grupales.


## Estructura del Repositorio

En la carpeta notebooks se encuentran apuntes personales y borradores de código realizado durante la tesis, con explicaicones sobre cada decisión que se tomó. En la carpeta references se encuentran todos aquellos archivos (de codigo y de literatura) que me ayudaron a entender la teoría y la implementación del código en el contexto de los Runaway Electrons en el tokamak GOLEM.

La carpeta relevante es TESIS, que se estructura de la siguiente forma

TESIS/
├── data_shots/                        # Caché local de señales (.wfm, .csv, .txt) para ejecución offline
├── funciones_analisis_individual/     # Módulos para estudio detallado de descargas individuales
│   ├── lectura_wfm.py                 # Decodificación de archivos binarios Tektronix WFM v3
│   ├── procesamiento.py               # Detección de picos, fases de descarga, calibración keV y ajuste espectral
│   └── visualizacion.py               # Gráficos temporales por fase, histogramas y espectros de energía
├── funciones_analisis_grupal/         # Módulos para barridos y comparación entre múltiples descargas
│   ├── procesar.py                    # Carga en memoria y resumen estadístico de parámetros del plasma
│   └── visualizar.py                  # Grillas comparativas multi-disparo
├── RE_34055.ipynb                     # Estudio individual: disparo 34055
├── RE_46470.ipynb                     # Estudio individual: disparo 46470
├── RE_46484.ipynb                     # Estudio individual: disparo 46484
├── RE_50958.ipynb                     # Estudio individual: disparo 50958
└── Analisis_automatizado.ipynb        # Comparación grupal por parámetros de operación


## Autoría

Este proyecto combina desarrollo propio con rutinas de base del grupo de investigación del tokamak GOLEM. El código adaptado de fuentes externas fue:
- *lectura_wfm.py*: Se basa en el decodificador binario de archivos .wfm del notebook diagnostic_runaways_JV.ipynb del equipo de GOLEM. Se optimizó para reducir el consumo de memoria RAM
- *Calibración y ajuste espectral en procesamiento.py*: Las funciones VoltokeV_CeBr, fce y ajustar_espectro provienen del notebook diagnostics_runaways_JV
- *Diagnósticos derivados en procesamiento.py*: La carga de datos de diagnósticos básicos así como los cálculos de la temperatura electrónica y el tiempo de confinamiento fueron extraídas y adaptadas desde el main.py de la aplicación GOLEM Tokamak Data Viewer para su ejecución en Jupyter Notebooks.

## Requisitos
Python 3.9 (parece?)
numpy, pandas, scipy, matplotlib, requests, lmfit
