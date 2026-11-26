import os
import time
import platform
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from scipy.stats import mannwhitneyu
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

SEED = 42
N_SAMPLES = 100
MAX_LEN_OPTIMIZADO = 128

np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 105)
print("⚡ AUDITORÍA DE LATENCIA END-TO-END EN CPU: FP32 vs. INT8 QUANTIZATION vs. TF-IDF (MANN-WHITNEY U)")
print("=" * 105)
print(f"🖥️ Entorno Hardware -> SO: {platform.system()} {platform.release()} | CPU: {platform.processor()} | PyTorch: {torch.__version__}")

# 1. Cargar corpus limpio y particiones oficiales
df = pd.read_csv("data/processed/corpus_unificado_limpio.csv", encoding="utf-8")
df_train_es = df[df['particion'] == 'train_es']
df_test_es = df[df['particion'] == 'test_es']

sample_df = df_test_es.sample(n=min(N_SAMPLES, len(df_test_es)), random_state=SEED)
textos_eval = (sample_df['asunto'].fillna('') + " " + sample_df['cuerpo'].fillna('')).str.strip().tolist()

# 2. Preparar Línea Base A (TF-IDF + Regresión Logística)
txt_tr_es = (df_train_es['asunto'].fillna('') + " " + df_train_es['cuerpo'].fillna('')).str.strip().tolist()
y_tr_es = df_train_es['etiqueta'].values

vec_tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
X_tr_tf = vec_tfidf.fit_transform(txt_tr_es)
clf_tfidf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
clf_tfidf.fit(X_tr_tf, y_tr_es)

# 3. Cargar XLM-RoBERTa Base (FP32) y Modelo Cuantizado (INT8)
MODEL_NAME = "xlm-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model_fp32 = AutoModel.from_pretrained(MODEL_NAME)
model_fp32.eval()

print("🔧 Aplicando Cuantización Dinámica INT8 sobre capas lineales de XLM-RoBERTa...")
try:
    model_int8 = torch.ao.quantization.quantize_dynamic(
        model_fp32, {torch.nn.Linear}, dtype=torch.qint8
    )
except Exception:
    model_int8 = torch.quantization.quantize_dynamic(
        model_fp32, {torch.nn.Linear}, dtype=torch.qint8
    )
model_int8.eval()

scaler = joblib.load("models/scaler.joblib")
svm_model = joblib.load("models/clasificador_phishing.joblib")


def inferir_xlmr_mean_pooling(texto: str, modelo_transformer: torch.nn.Module) -> int:
    inputs = tokenizer(
        texto,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN_OPTIMIZADO,
        padding=True
    )
    with torch.inference_mode():
        outputs = modelo_transformer(**inputs)
        attention_mask = inputs['attention_mask'].unsqueeze(-1)
        token_embeddings = outputs.last_hidden_state
        sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
        sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
        mean_emb = (sum_embeddings / sum_mask).numpy()

    emb_scaled = scaler.transform(mean_emb)
    return int(svm_model.predict(emb_scaled)[0])


def inferir_tfidf(texto: str) -> int:
    vec = vec_tfidf.transform([texto])
    return int(clf_tfidf.predict(vec)[0])


# 4. Warm-up (calentamiento de cachés y memoria)
for _ in range(5):
    _ = inferir_tfidf(textos_eval[0])
    _ = inferir_xlmr_mean_pooling(textos_eval[0], model_fp32)
    _ = inferir_xlmr_mean_pooling(textos_eval[0], model_int8)

print(f"\n🧪 Ejecutando medición individual correo por correo (n={len(textos_eval)}, max_length={MAX_LEN_OPTIMIZADO})...")

lat_tfidf = []
lat_fp32 = []
lat_int8 = []

for txt in textos_eval:
    # A. TF-IDF + Regresión Logística
    t0 = time.perf_counter()
    _ = inferir_tfidf(txt)
    lat_tfidf.append((time.perf_counter() - t0) * 1000.0)

    # B. XLM-RoBERTa FP32 + Mean Pooling + SVM
    t0 = time.perf_counter()
    _ = inferir_xlmr_mean_pooling(txt, model_fp32)
    lat_fp32.append((time.perf_counter() - t0) * 1000.0)

    # C. XLM-RoBERTa INT8 + Mean Pooling + SVM
    t0 = time.perf_counter()
    _ = inferir_xlmr_mean_pooling(txt, model_int8)
    lat_int8.append((time.perf_counter() - t0) * 1000.0)

lat_tfidf = np.array(lat_tfidf)
lat_fp32 = np.array(lat_fp32)
lat_int8 = np.array(lat_int8)


def resumir_latencia(nombre: str, arr: np.ndarray) -> dict:
    return {
        "Arquitectura": nombre,
        "Media (ms)": round(float(np.mean(arr)), 2),
        "DE (ms)": round(float(np.std(arr)), 2),
        "Mediana P50 (ms)": round(float(np.median(arr)), 2),
        "P95 (ms)": round(float(np.percentile(arr, 95)), 2),
        "P99 (ms)": round(float(np.percentile(arr, 99)), 2)
    }


resumenes = [
    resumir_latencia("Línea Base A: TF-IDF + Reg. Logística", lat_tfidf),
    resumir_latencia("Propuesta Base: XLM-R FP32 + Mean + SVM", lat_fp32),
    resumir_latencia("Propuesta Optimizada: XLM-R INT8 + Mean + SVM", lat_int8),
]

# 5. Pruebas no paramétricas Mann-Whitney U
u_fp32_int8, p_fp32_int8 = mannwhitneyu(lat_fp32, lat_int8, alternative='two-sided')
u_int8_tfidf, p_int8_tfidf = mannwhitneyu(lat_int8, lat_tfidf, alternative='two-sided')
reduccion_mediana_pct = ((np.median(lat_fp32) - np.median(lat_int8)) / np.median(lat_fp32)) * 100.0

print("\n" + "=" * 105)
print("📊 TABLA 1: BENCHMARK DE LATENCIA END-TO-END POR CORREO EN CPU (n=100 PRUEBA CIEGA)")
print("=" * 105)
print(f"{'Arquitectura':<46} | {'Media ± DE (ms)':<18} | {'Mediana P50':<12} | {'P95 (ms)':<10} | {'P99 (ms)'}")
print("-" * 105)
for r in resumenes:
    media_de = f"{r['Media (ms)']:6.2f} ± {r['DE (ms)']:5.2f}"
    print(f"{r['Arquitectura']:<46} | {media_de:<18} | {r['Mediana P50 (ms)']:8.2f} ms  | {r['P95 (ms)']:7.2f} ms | {r['P99 (ms)']:7.2f} ms")
print("=" * 105)

print("\n🧪 TABLA 2: PRUEBA ESTADÍSTICA DE MANN-WHITNEY U SOBRE DISTRIBUCIONES DE LATENCIA")
print("=" * 105)
print(f"• Comparación 1 (XLM-R FP32 vs. XLM-R INT8)  -> U = {u_fp32_int8:.1f} | p-value = {p_fp32_int8:.4e} | Reducción Mediana: {reduccion_mediana_pct:+.2f}%")
print(f"• Comparación 2 (XLM-R INT8 vs. TF-IDF Base) -> U = {u_int8_tfidf:.1f} | p-value = {p_int8_tfidf:.4e}")
print("=" * 105)

# Exportar reportes y gráfica
os.makedirs("reports", exist_ok=True)
pd.DataFrame(resumenes).to_csv("reports/auditoria_latencia_comparativa.csv", index=False, encoding="utf-8")

plt.figure(figsize=(9, 5.5))
plt.boxplot(
    [lat_tfidf, lat_int8, lat_fp32],
    tick_labels=["TF-IDF + LR\n(Línea Base A)", "XLM-R INT8 + SVM\n(Optimizado)", "XLM-R FP32 + SVM\n(Sin Cuantizar)"],
    patch_artist=True,
    boxprops=dict(facecolor="#DBEAFE", color="#1E3A8A"),
    medianprops=dict(color="#DC2626", linewidth=2)
)
plt.ylabel("Latencia End-to-End por Correo (ms)", fontsize=10)
plt.title("Distribución de Latencia de Inferencia en CPU (n=100 correos SpaPhish)", fontsize=11.5, fontweight='bold', pad=12)
plt.grid(True, axis='y', linestyle='--', alpha=0.55)
plt.tight_layout()
plt.savefig("reports/comparativa_latencia_cpu.png", dpi=300)
plt.close()

print("\n💾 Reporte guardado en 'reports/auditoria_latencia_comparativa.csv'")
print("📈 Gráfica guardada en 'reports/comparativa_latencia_cpu.png'\n")
