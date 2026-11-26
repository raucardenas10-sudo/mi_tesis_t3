import os
import re
import hashlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

SEED = 42
UMBRAL_SIMILITUD_COSENO = 0.80


def calcular_hash(texto: str) -> str:
    """Genera firma MD5 sobre el texto normalizado para unicidad exacta."""
    if not isinstance(texto, str):
        return ""
    texto_norm = re.sub(r'\s+', ' ', texto).strip().lower()
    return hashlib.md5(texto_norm.encode('utf-8')).hexdigest()


def limpiar_texto(texto: str) -> str:
    """Elimina etiquetas HTML residuales, normaliza URLs ofuscadas y limpia caracteres corruptos."""
    if not isinstance(texto, str):
        return ""
    texto = texto.replace("[.]", ".").replace("[@]", "@")
    texto = texto.replace("\ufffd", " ")
    texto = re.sub(r'<[^>]+>', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto


def filtrar_casi_duplicados(df: pd.DataFrame, umbral: float = 0.80) -> tuple[pd.DataFrame, int]:
    """
    Detecta y elimina casi-duplicados mediante similitud coseno sobre TF-IDF (n-gramas 1-2).
    Retorna el DataFrame filtrado y la cantidad de registros purgados.
    """
    textos = (df['asunto'].fillna('') + " " + df['cuerpo'].fillna('')).str.strip().tolist()
    if len(textos) <= 1:
        return df.reset_index(drop=True), 0

    vectorizador = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=12000)
    matriz_tfidf = vectorizador.fit_transform(textos)
    sim_matrix = cosine_similarity(matriz_tfidf)

    n = len(textos)
    mantener = np.ones(n, dtype=bool)
    for i in range(n):
        if not mantener[i]:
            continue
        dups = np.where(sim_matrix[i, i + 1:] >= umbral)[0] + (i + 1)
        mantener[dups] = False

    purgados = int((~mantener).sum())
    return df[mantener].reset_index(drop=True), purgados


print("🔄 Iniciando Módulo ETL Auditado: CEAS-2008 + SpaPhish + SpearPhishMX + Control Casi-Duplicados...")

# ==============================================================================
# 1. CORPUS EN INGLÉS (CEAS 2008 - 18,000 muestras balanceadas para entrenamiento)
# ==============================================================================
ruta_ingles = "data/raw/dataset_ingles_28k.csv"
df_en_raw = pd.read_csv(ruta_ingles, encoding="utf-8", on_bad_lines="skip")

df_en = df_en_raw[['subject', 'body', 'label']].copy()
df_en.columns = ['asunto', 'cuerpo', 'etiqueta']
df_en['asunto'] = df_en['asunto'].fillna("").apply(limpiar_texto)
df_en['cuerpo'] = df_en['cuerpo'].fillna("").apply(limpiar_texto)
df_en['etiqueta'] = pd.to_numeric(df_en['etiqueta'], errors='coerce')
df_en = df_en.dropna(subset=['etiqueta']).copy()
df_en['etiqueta'] = df_en['etiqueta'].astype(int)

# Deduplicación exacta MD5 en inglés
df_en['hash'] = (df_en['asunto'] + " " + df_en['cuerpo']).apply(calcular_hash)
df_en_unicos = df_en.drop_duplicates(subset=['hash']).drop(columns=['hash']).reset_index(drop=True)

# Muestreo balanceado de 18,000 correos reales en inglés (9,000 Phishing / 9,000 HAM)
phish_en = df_en_unicos[df_en_unicos['etiqueta'] == 1].sample(n=9000, random_state=SEED)
ham_en = df_en_unicos[df_en_unicos['etiqueta'] == 0].sample(n=9000, random_state=SEED)

df_en_final = pd.concat([phish_en, ham_en]).sample(frac=1, random_state=SEED).reset_index(drop=True)
df_en_final['idioma'] = 'en'
df_en_final['origen'] = 'CEAS-2008'
df_en_final['particion'] = 'train_en'
df_en_final['id_correo'] = [f"EN_CEAS_{i+1:05d}" for i in range(len(df_en_final))]

# ==============================================================================
# 2. CORPUS EN ESPAÑOL REAL VERIFICABLE (SpaPhish + SpearPhishMX)
# ==============================================================================
# 2.1 SpaPhish (delimitador coma)
ruta_spaphish = "data/raw/Spaphish dataset - DiB.csv"
df_spa_raw = pd.read_csv(ruta_spaphish, sep=",", encoding="utf-8-sig", on_bad_lines="skip")
df_spa = df_spa_raw[['subject', 'body', 'Label']].copy()
df_spa.columns = ['asunto', 'cuerpo', 'etiqueta']
df_spa['asunto'] = df_spa['asunto'].fillna("").apply(limpiar_texto)
df_spa['cuerpo'] = df_spa['cuerpo'].fillna("").apply(limpiar_texto)
df_spa['etiqueta'] = pd.to_numeric(df_spa['etiqueta'], errors='coerce')
df_spa = df_spa.dropna(subset=['etiqueta']).copy()
df_spa['etiqueta'] = df_spa['etiqueta'].astype(int)
df_spa['origen'] = 'SpaPhish-2026'

# 2.2 SpearPhishMX (delimitador punto y coma)
ruta_spearmx = "data/raw/SpearPhishMX_dataset_publico.csv"
df_mx_raw = pd.read_csv(ruta_spearmx, sep=";", encoding="utf-8-sig", on_bad_lines="skip")
df_mx = df_mx_raw[['asunto', 'cuerpo_sanitizado', 'etiqueta']].copy()
df_mx.columns = ['asunto', 'cuerpo', 'etiqueta']
df_mx['asunto'] = df_mx['asunto'].fillna("").apply(limpiar_texto)
df_mx['cuerpo'] = df_mx['cuerpo'].fillna("").apply(limpiar_texto)
df_mx['etiqueta'] = pd.to_numeric(df_mx['etiqueta'], errors='coerce')
df_mx = df_mx.dropna(subset=['etiqueta']).copy()
df_mx['etiqueta'] = df_mx['etiqueta'].astype(int)
df_mx['origen'] = 'SpearPhishMX-2026'

# Unificar ambos corpus reales en español
df_es = pd.concat([df_spa, df_mx], ignore_index=True)
df_es = df_es[(df_es['asunto'] + " " + df_es['cuerpo']).str.strip().str.len() > 15].reset_index(drop=True)

# Paso 2A: Deduplicación exacta MD5 cruzada entre SpaPhish y SpearPhishMX
df_es['hash'] = (df_es['asunto'] + " " + df_es['cuerpo']).apply(calcular_hash)
dup_md5_es = int(df_es.duplicated(subset=['hash']).sum())
df_es_md5 = df_es.drop_duplicates(subset=['hash']).drop(columns=['hash']).reset_index(drop=True)

# Paso 2B: Control de casi-duplicados (Similitud Coseno >= 0.80)
df_es_limpio, dup_cos_es = filtrar_casi_duplicados(df_es_md5, umbral=UMBRAL_SIMILITUD_COSENO)

# Partición estratificada estricta: Prueba ciega fija de 600 correos (300 Phishing / 300 HAM)
# y el resto como Pool de Entrenamiento en Español
phish_es_all = df_es_limpio[df_es_limpio['etiqueta'] == 1]
ham_es_all = df_es_limpio[df_es_limpio['etiqueta'] == 0]

test_phish_es, train_phish_es = train_test_split(phish_es_all, train_size=300, random_state=SEED)
test_ham_es, train_ham_es = train_test_split(ham_es_all, train_size=300, random_state=SEED)

df_test_es = pd.concat([test_phish_es, test_ham_es]).sample(frac=1, random_state=SEED).reset_index(drop=True)
df_test_es['particion'] = 'test_es'

df_train_es = pd.concat([train_phish_es, train_ham_es]).sample(frac=1, random_state=SEED).reset_index(drop=True)
df_train_es['particion'] = 'train_es'

df_es_final = pd.concat([df_train_es, df_test_es]).reset_index(drop=True)
df_es_final['idioma'] = 'es'
df_es_final['id_correo'] = [
    f"ES_{'SPAPHISH' if orig == 'SpaPhish-2026' else 'SPEARMX'}_{i+1:04d}"
    for i, orig in enumerate(df_es_final['origen'])
]

# ==============================================================================
# 3. CONSOLIDACIÓN DEL CORPUS REAL (SIN MEZCLAR SINTÉTICOS PARA EVITAR FUGA)
# ==============================================================================
cols_finales = ['id_correo', 'asunto', 'cuerpo', 'idioma', 'etiqueta', 'origen', 'particion']
df_real_final = pd.concat([df_en_final[cols_finales], df_es_final[cols_finales]]).reset_index(drop=True)

# Verificación global de unicidad MD5 cruzada
df_real_final['hash_global'] = (df_real_final['asunto'] + " " + df_real_final['cuerpo']).apply(calcular_hash)
dup_cruzados = int(df_real_final.duplicated(subset=['hash_global']).sum())
if dup_cruzados > 0:
    df_real_final = df_real_final.drop_duplicates(subset=['hash_global'], keep='first').reset_index(drop=True)
df_real_final = df_real_final.drop(columns=['hash_global'])

os.makedirs("data/processed", exist_ok=True)
ruta_salida_real = "data/processed/corpus_unificado_limpio.csv"
df_real_final.to_csv(ruta_salida_real, index=False, encoding="utf-8")

# ==============================================================================
# 4. AISLAMIENTO DEL CORPUS SINTÉTICO FISI (Prueba de Consistencia ES4 / CP04)
# ==============================================================================
ruta_fisi = "data/raw/fisi_synthetic_200.csv"
df_fisi = pd.read_csv(ruta_fisi, encoding="utf-8-sig")
df_fisi['asunto'] = df_fisi['asunto'].fillna("").apply(limpiar_texto)
df_fisi['cuerpo'] = df_fisi['cuerpo'].fillna("").apply(limpiar_texto)
df_fisi['origen'] = 'FISI-Synthetic'
df_fisi['particion'] = 'consistencia_fisi'
df_fisi['plantilla_base'] = df_fisi['asunto'].apply(lambda s: re.sub(r'#\d+', '', s).strip())

ruta_salida_fisi = "data/processed/fisi_consistencia_test.csv"
df_fisi.to_csv(ruta_salida_fisi, index=False, encoding="utf-8")

# ==============================================================================
# 5. REPORTE DE TRAZABILIDAD DE PARTICIONES
# ==============================================================================
print("\n" + "=" * 75)
print("✅ ETL COMPLETADO CON CONTROL DE UNICIDAD Y SIN FUGA DE DATOS")
print("=" * 75)
print(f"• SpaPhish bruto leído:               {len(df_spa_raw)} registros")
print(f"• SpearPhishMX bruto leído:           {len(df_mx_raw)} registros")
print(f"• Total español real combinado:       {len(df_es)} registros")
print(f"• Duplicados exactos MD5 purgados:    {dup_md5_es}")
print(f"• Casi-duplicados (cos >= {UMBRAL_SIMILITUD_COSENO}):      {dup_cos_es}")
print(f"• Español real limpio utilizable:     {len(df_es_limpio)} registros reales")
print(f"  -> Desglose limpio por origen:      {df_es_limpio['origen'].value_counts().to_dict()}")
print("-" * 75)
print("Distribución exacta por partición en 'corpus_unificado_limpio.csv':")
for part, grupo in df_real_final.groupby('particion'):
    n_phish = int((grupo['etiqueta'] == 1).sum())
    n_ham = int((grupo['etiqueta'] == 0).sum())
    fuentes = ", ".join(grupo['origen'].unique())
    print(f"  - {part:<12}: {len(grupo):>5} correos ({n_phish} Phishing / {n_ham} HAM) | Fuentes: {fuentes}")
print("-" * 75)
print(f"• Conjunto FISI aislado (ES4/CP04):   {len(df_fisi)} correos ({df_fisi['plantilla_base'].nunique()} plantillas base) -> {ruta_salida_fisi}")
print("=" * 75)
