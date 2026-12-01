# 🛡️ Detección Híbrida Multilingüe de Phishing mediante Transformers y SVM (FISI-UNMSM)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/ONNX_Runtime-INT8_Quantized-orange.svg)](https://onnxruntime.ai/)
[![Model](https://img.shields.io/badge/XLM--RoBERTa-Base-green.svg)](https://huggingface.co/xlm-roberta-base)
[![Classifier](https://img.shields.io/badge/SVM-Kernel_RBF-purple.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-UNMSM_Academic-lightgrey.svg)]()

> **Proyecto de Tesis II — Versión Final Auditada (Subsanación N1–N4)**  
> **Escuela Profesional de Ingeniería de Sistemas — Grupo A (Aporte Conceptual / Teórico)**  
> **Facultad de Ingeniería de Sistemas e Informática (FISI)**  
> **Universidad Nacional Mayor de San Marcos (UNMSM)**  

---

## 📌 Datos de la Investigación

- **Código de Tesis:** T3
- **Título de la Tesis:** Desarrollo y Evaluación de un Pipeline Híbrido Cross-Lingual basado en Transformers Multilingües y Algoritmos de Machine Learning para la Detección de Correos Phishing en Entornos Universitarios con Aplicación en la FISI – UNMSM.
- **Tesista:** Cárdenas Cacha, Aldair Raúl
- **Asesor de Tesis:** Mg. Daniel Alfonso Quinto Pazce
- **Sección de Clase:** G6 (2026-II)
- **Comité Evaluador de Expertos (Diseño de Validación):**
  1. **Ing. Gelber Christian Uscuchagua Flores** (FISI – UNMSM)

---

## 📋 Resumen de la Propuesta

Esta investigación propone un marco de transferencia *cross-lingual* *few-shot* para la detección temprana de correos electrónicos de *phishing* en español institucional. El artefacto combina la representación semántica contextual de **XLM-RoBERTa Base** (vía agregación **Mean Pooling** cuantizada dinámicamente a precisión **ONNX INT8**) con la separación no lineal de una **Máquina de Vectores de Soporte (SVM)** con Kernel RBF.

El sistema aprovecha un corpus real masivo en inglés (`18,000` registros de **CEAS-2008**) junto con un conjunto acotado de correos reales en español (`2,242` registros deduplicados de **SpaPhish v5** y **SpearPhishMX v2**), demostrando ganancias estadísticamente significativas en escenarios de escasez de datos locales ($k \in [50, 250]$, $p < 0.005$ en prueba exacta de McNemar) y consistencia semántica *zero-shot* sobre plantillas sintéticas representativas del dominio universitario FISI-UNMSM ($n = 200$ correos sintéticos aislados, $\text{F1-Phishing} = 0.9417$, $\text{ROC-AUC} = 0.9908$).

---

## 🏗️ Arquitectura del Pipeline Extremo a Extremo

```text
+-------------------+      +----------------------------------+      +------------------------+
| Correo Entrante   | ---> | Tokenización XLM-RoBERTa (INT8)  | ---> | Extracción Embedding   |
| (Asunto + Cuerpo) |      | (max_length = 128)               |      | Mean Pooling (768 dim) |
+-------------------+      +----------------------------------+      +------------------------+
                                                                                 |
                                                                                 v
+-------------------+      +----------------------------------+      +------------------------+
| Diagnóstico Final | <--- | Clasificación Supervisada        | <--- | Estandarización        |
| (Phishing / HAM)  |      | SVM (Kernel RBF, C=1.0)          |      | StandardScaler         |
+-------------------+      +----------------------------------+      +------------------------+
```

---

## 📊 Cuadros Comparativos de Evidencia Empírica

### 0. Trazabilidad, Deduplicación y Partición del Corpus (Sin Fuga de Datos)

Consolidación auditada de tres corpus públicos verificables (depurados mediante hash exacto **MD5** y filtrado semántico de casi-duplicados con similitud coseno $\cos < 0.80$) más un conjunto sintético aislado para validación de consistencia *zero-shot*:

| Partición / Rol | Fuente(s) de Datos | Idioma | Registros Brutos | Purgados (MD5 / $\cos \ge 0.80$) | Registros Limpios | Phishing (1) | HAM (0) | Uso en el Pipeline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`train_en`** | CEAS-2008 (*Spam/Phishing Challenge*) | EN | 28,000+ | Muestreo estratificado | **18,000** | 9,000 | 9,000 | Base de transferencia *cross-lingual* |
| **`train_es`** | SpaPhish v5 + SpearPhishMX v2 | ES | 4,401 *(combinado)* | 3 MD5 + 1,556 $\cos \ge 0.80$ | **2,242** | 1,741 | 501 | Pool de adaptación local ($k$-samples) |
| **`test_es`** | SpaPhish v5 + SpearPhishMX v2 | ES | *(Partición ciega fija)* | Control cruzado MD5 = 0 | **600** | 300 | 300 | Prueba ciega real balanceada |
| **`consistencia_fisi`** | FISI-UNMSM Sintético (`76` plantillas) | ES | 200 | 100 % aislado | **200** | 100 | 100 | Prueba ciega sintética *Zero-Shot* |
| **Total Consolidado** | **4 fuentes (3 reales + 1 sintética)** | **EN/ES** | — | **1,559 duplicados ES purgados** | **21,042** | **11,141** | **9,901** | **`20,842` reales + `200` FISI aislados** |

> **Nota de trazabilidad:** Del total de `2,842` correos reales únicos en español (`2,242 train_es` + `600 test_es`), **`1,864`** provienen de *SpearPhishMX v2* (`DOI: 10.17632/h4bxjk84jb.2`) y **`978`** de *SpaPhish v5* (`DOI: 10.17632/hz2d6gz7pc.5`). El conjunto `consistencia_fisi` corresponde a plantillas sintéticas generadas para evaluar consistencia semántica sin exponer tráfico real de buzones productivos, y ningún registro suyo intervino en el entrenamiento ni en el escalamiento.

### 1. Benchmark de Clasificadores y Pooling en Prueba Ciega Real ($n = 600$)

Evaluación sobre prueba ciega fija balanceada en español ($300$ Phishing / $300$ HAM provenientes de **SpaPhish v5** y **SpearPhishMX v2**) tras deduplicación exacta MD5 y control de casi-duplicados ($\cos < 0.80$). Fuente: `reports/benchmark_modelos_limpio.csv`.

| Modelo / Estrategia | Pooling | F1-Phishing | Macro-F1 | Precision | Recall | FPR | ROC-AUC | Estado / Rol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SVM (Kernel RBF)** | **Mean Pooling** | **0.8854** | **0.8759** | **0.8266** | **0.9533** | **0.2000** | **0.9733** | **Modelo Seleccionado** |
| Regresión Logística | Mean Pooling | 0.8706 | 0.8570 | 0.8011 | 0.9533 | 0.2367 | 0.9518 | Baseline Lineal Denso |
| Regresión Logística *(ablación)* | Token `[CLS]` | 0.8627 | 0.8466 | 0.7879 | 0.9533 | 0.2567 | — | Estrategia `[CLS]` Descartada |
| Random Forest | Mean Pooling | 0.8101 | 0.7645 | 0.6971 | 0.9667 | 0.4200 | 0.9524 | Baseline Ensamble |
| Gaussian Naive Bayes | Mean Pooling | 0.5707 | 0.3896 | 0.4644 | 0.7400 | 0.8533 | 0.4215 | Baseline Probabilístico |

### 2. Curva de Transferencia *Few-Shot* y Pruebas Estadísticas Pareadas (5 Semillas, $n = 600$)

Evaluación multisemilla (`42, 123, 777, 999, 2024`) comparando el entrenamiento **Cross-Lingual** (`18,000 EN + k ES`), **Mono-Español XLM-R** (`solo k ES`) y la **Línea Base Clásica TF-IDF + Regresión Logística** (`solo k ES`). Fuentes: `reports/resultados_curva_k_dos_brazos.csv` y `reports/pruebas_estadisticas_mcnemar_bootstrap.csv`.

| $k$-Samples ES | Cross-Lingual F1 (%) | Mono-ES XLM-R F1 (%) | Mono-ES TF-IDF F1 (%) | McNemar $p$-val (Cross vs. Mono) | $\Delta\text{F1}$ Bootstrap IC 95% (Seed 42) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$k = 0$ (Zero-Shot)** | $28.50\% \pm 0.00\%$ | N/A | N/A | Baseline 0-shot | Brecha sin adaptación local |
| **$k = 50$** | **$73.82\% \pm 2.70\%$** | $70.09\% \pm 2.90\%$ | $66.67\% \pm 0.00\%$ | **$3.30 \times 10^{-6}$ (SÍ)** | $+2.57\text{ pp } [+0.58, +4.40]$ |
| **$k = 100$** | **$79.33\% \pm 2.34\%$** | $75.19\% \pm 2.81\%$ | $66.79\% \pm 0.15\%$ | **$4.56 \times 10^{-3}$ (SÍ)** | $+1.90\text{ pp } [+0.48, +3.36]$ |
| **$k = 150$** | **$81.31\% \pm 1.20\%$** | $78.17\% \pm 2.30\%$ | $67.89\% \pm 0.68\%$ | **$1.01 \times 10^{-5}$ (SÍ)** | $+3.66\text{ pp } [+1.99, +5.47]$ |
| **$k = 200$** | **$81.36\% \pm 1.05\%$** | $79.54\% \pm 1.73\%$ | $68.77\% \pm 1.07\%$ | **$1.17 \times 10^{-4}$ (SÍ)** | $+3.13\text{ pp } [+1.45, +4.92]$ |
| **$k = 250$** | **$81.95\% \pm 0.58\%$** | $80.56\% \pm 1.27\%$ | $70.71\% \pm 0.48\%$ | **$8.62 \times 10^{-4}$ (SÍ)** | $+2.73\text{ pp } [+1.05, +4.47]$ |
| **$k = 500$** | $84.17\% \pm 1.00\%$ | $83.53\% \pm 1.36\%$ | $76.82\% \pm 0.15\%$ | $8.95 \times 10^{-2}$ (NO) | $+1.31\text{ pp } [+0.00, +2.79]$ |
| **$k = 1000$** | $86.71\% \pm 0.56\%$ | $86.53\% \pm 0.81\%$ | $82.65\% \pm 0.73\%$ | $6.90 \times 10^{-1}$ (NO) | $-0.43\text{ pp } [-1.71, +0.94]$ |
| **$k = 1500$** | $87.67\% \pm 0.95\%$ | $87.57\% \pm 0.86\%$ | $85.17\% \pm 0.89\%$ | $8.15 \times 10^{-1}$ (NO) | $+0.18\text{ pp } [-1.02, +1.39]$ |
| **$k = 2242$ (Total)** | **$88.54\% \pm 0.00\%$** | $88.51\% \pm 0.00\%$ | $87.33\% \pm 0.00\%$ | $1.0000$ (NO) | $+0.03\text{ pp } [-1.25, +1.27]$ |

### 3. Prueba de Consistencia Semántica *Zero-Shot* sobre Plantillas Sintéticas FISI-UNMSM ($n = 200$)

Evaluación ciega sobre $200$ correos sintéticos representativos del entorno universitario FISI-UNMSM (`100` Phishing / `100` HAM, generados a partir de `76` plantillas base) mantenidos **100 % aislados fuera del entrenamiento** (0 muestras sintéticas vistas durante el ajuste; no corresponde a tráfico real de buzones productivos). Fuente: `reports/consistencia_institucional_fisi.csv`.

| Escenario de Evaluación | F1-Phishing | Macro-F1 | Precision | Recall | FPR | ROC-AUC | Matriz (`TP / FN / TN / FP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transferencia Real $\rightarrow$ FISI Sintético Zero-Shot** | **0.9417** | **0.9399** | **0.9151** | **0.9700** | **0.0900** | **0.9908** | `97 / 3 / 91 / 9` |

### 4. Benchmarking de Latencia de Extremo a Extremo en CPU ($n = 100$)

Medición individual correo por correo (`batch_size = 1`, `max_length = 128`, sin *minibatches*) en CPU con prueba no paramétrica de Mann-Whitney $U$. Fuente: `reports/auditoria_latencia_comparativa.csv`.

| Arquitectura | Media ± DE (ms) | Mediana $P_{50}$ | Percentil $P_{95}$ | Percentil $P_{99}$ | Meta RNF | Estado |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Línea Base A: TF-IDF + Reg. Logística | $1.36 \pm 0.78\text{ ms}$ | $1.13\text{ ms}$ | $3.07\text{ ms}$ | $4.77\text{ ms}$ | Referencia | Baseline Léxico |
| Propuesta Base: XLM-R FP32 + Mean + SVM | $94.61 \pm 26.37\text{ ms}$ | $90.96\text{ ms}$ | $137.42\text{ ms}$ | $157.63\text{ ms}$ | $< 50\text{ ms}$ | Excede umbral |
| **Propuesta Optimizada: XLM-R INT8 + Mean + SVM** | **$43.42 \pm 13.57\text{ ms}$** | **$40.33\text{ ms}$** | **$66.27\text{ ms}$** | **$70.35\text{ ms}$** | **$< 50\text{ ms}$** | **CUMPLE en Media/Mediana ($-54.11\%$, $p < 0.0001$)** |

---

## 📁 Estructura del Repositorio

```text
mi_tesis_t3/
├── data/
│   ├── processed/
│   │   ├── corpus_unificado_limpio.csv              # Corpus real deduplicado (20,842 registros)
│   │   ├── fisi_consistencia_test.csv               # Conjunto sintético FISI aislado (200 registros)
│   │   ├── X_mean_limpio.npy                        # Embeddings Mean Pooling corpus real (20842 x 768)
│   │   ├── X_cls_limpio.npy                         # Embeddings Token [CLS] corpus real (20842 x 768)
│   │   ├── X_mean_fisi.npy                          # Embeddings Mean Pooling FISI (200 x 768)
│   │   └── X_cls_fisi.npy                           # Embeddings Token [CLS] FISI (200 x 768)
│   └── raw/
│       ├── dataset_ingles_28k.csv                   # Corpus CEAS-2008 en inglés
│       ├── Spaphish dataset - DiB.csv               # SpaPhish v5 (DOI: 10.17632/hz2d6gz7pc.5)
│       ├── SpearPhishMX_dataset_publico.csv         # SpearPhishMX v2 (DOI: 10.17632/h4bxjk84jb.2)
│       └── fisi_synthetic_200.csv                   # Conjunto sintético FISI (200 muestras)
├── models/
│   ├── clasificador_phishing.joblib                 # Clasificador SVM (Kernel RBF, C=1.0)
│   ├── scaler.joblib                                # Normalizador StandardScaler
│   └── metadata_pipeline.json                       # Metadatos y métricas congeladas del modelo
├── reports/
│   ├── benchmark_modelos_limpio.csv                 # Benchmark de clasificadores y pooling (n=600)
│   ├── consistencia_institucional_fisi.csv          # Resultados Zero-Shot sintético FISI (n=200)
│   ├── resultados_curva_k_dos_brazos.csv            # Curva de aprendizaje few-shot (5 semillas)
│   ├── pruebas_estadisticas_mcnemar_bootstrap.csv   # Pruebas McNemar exacto y Bootstrap IC 95%
│   ├── auditoria_latencia_comparativa.csv           # Benchmark de latencia CPU (FP32 vs. INT8)
│   ├── curva_roc_auc.png                            # Curvas ROC-AUC comparativas (n=600)
│   ├── curva_k_dos_brazos.png                       # Gráfica de curva de aprendizaje de tres brazos
│   └── comparativa_latencia_cpu.png                 # Gráfica comparativa de latencia end-to-end
├── scripts/
│   ├── unificar_datasets.py                         # Paso 1: ETL, limpieza y deduplicación (cos < 0.80)
│   ├── reparar_encoding.py                          # Utilidad de normalización de codificación UTF-8
│   ├── auditoria_duplicados.py                      # Auditoría de duplicados exactos (MD5) y semánticos
│   ├── extraer_embeddings.py                        # Paso 2: Extracción vectorial con XLM-RoBERTa Base
│   ├── entrenar_pipeline.py                         # Paso 3: Entrenamiento, benchmark y prueba FISI
│   ├── reexportar_modelo.py                         # Serialización y congelamiento de artefactos Joblib
│   ├── auditoria_crosslingual.py                    # Validación auxiliar de transferencia cross-lingual
│   ├── auditoria_few_vs_zero.py                     # Contraste preliminar Zero-Shot vs. Few-Shot
│   ├── auditoria_curva_k.py                         # Paso 4: Curva k, McNemar y Bootstrap pareado
│   ├── auditoria_latencia.py                        # Medición base de latencia FP32 en CPU
│   ├── auditoria_latencia_optimizada.py             # Paso 5: Cuantización ONNX INT8 y Mann-Whitney U
│   └── generar_fisi_sintetico.py                    # Generación de muestras sintéticas de consistencia FISI
├── app.py                                           # Prototipo visual interactivo (Streamlit)
├── requirements.txt                                 # Dependencias exactas del proyecto
├── .gitignore                                       # Reglas de exclusión de Git
└── README.md                                        # Documentación principal
```

---

## 🚀 Instrucciones para Reproducir el Proyecto

### 1. Clonar el repositorio e instalar dependencias
```bash
git clone [https://github.com/raucardenas10-sudo/mi_tesis_t3.git](https://github.com/raucardenas10-sudo/mi_tesis_t3.git)
cd mi_tesis_t3
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Ejecutar el pipeline y las auditorías de validación
```bash
# Paso 1: Limpieza, deduplicación (MD5 + cos < 0.80) y partición sin fuga
python scripts/unificar_datasets.py

# Paso 2: Extracción de embeddings (Mean Pooling y [CLS])
python scripts/extraer_embeddings.py

# Paso 3: Entrenamiento del modelo congelado y evaluación FISI Zero-Shot
python scripts/entrenar_pipeline.py

# Paso 4: Auditoría de Curva k-Samples + McNemar exacto + Bootstrap IC 95%
python scripts/auditoria_curva_k.py

# Paso 5: Auditoría de Latencia End-to-End en CPU (FP32 vs. ONNX INT8) + Mann-Whitney U
python scripts/auditoria_latencia_optimizada.py
```

### 3. Desplegar la interfaz gráfica demostrativa (Streamlit)
```bash
streamlit run app.py
```

### 4. Video Demostrativo
Puedes visualizar la demostración en vivo del prototipo funcional, incluyendo la explicación técnica de las subsanaciones y la evaluación interactiva en tiempo real en la interfaz de Streamlit, en el siguiente enlace:

🎥 **Ver Video de Demostración del Prototipo en Google Drive:**  
https://drive.google.com/file/d/1xufduZOMQ0b1H2ZBBjexdiyVFFdjzzm2/view?usp=sharing