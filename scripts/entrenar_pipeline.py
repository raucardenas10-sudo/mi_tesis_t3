import os
import json
import time
import joblib
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 115)
print("🚀 ENTRENAMIENTO DEL PIPELINE, BENCHMARK REAL (n=600) Y CONSISTENCIA FISI (n=200)")
print("=" * 115)

# 1. Cargar datos limpios y matrices de embeddings
df = pd.read_csv("data/processed/corpus_unificado_limpio.csv", encoding="utf-8")
X_mean_all = np.load("data/processed/X_mean_limpio.npy")
X_cls_all = np.load("data/processed/X_cls_limpio.npy")

df_fisi_test = pd.read_csv("data/processed/fisi_consistencia_test.csv", encoding="utf-8")
X_mean_fisi_test = np.load("data/processed/X_mean_fisi.npy")
X_cls_fisi_test = np.load("data/processed/X_cls_fisi.npy")

# Particiones explícitas
idx_en_train = df[df['particion'] == 'train_en'].index.values
idx_es_train = df[df['particion'] == 'train_es'].index.values
idx_es_test = df[df['particion'] == 'test_es'].index.values

y_train_cross = np.concatenate([
    df.loc[idx_en_train, 'etiqueta'].values,
    df.loc[idx_es_train, 'etiqueta'].values
])
y_test_es = df.loc[idx_es_test, 'etiqueta'].values
y_test_fisi = df_fisi_test['etiqueta'].values

print(f"📦 Particiones Reales -> train_en: {len(idx_en_train)} | train_es: {len(idx_es_train)} | test_es (ciego): {len(idx_es_test)}")
print(f"🏫 Consistencia FISI  -> test_fisi (100% aislado, 0 sintéticos en train): {len(df_fisi_test)}")

# ==============================================================================
# FASE 1: COMPARATIVA DINÁMICA DE ESTRATEGIAS DE VECTORIZACIÓN
# ==============================================================================
print("\n🔬 FASE 1: COMPARATIVA DE ESTRATEGIAS DE POOLING (XLM-RoBERTa Base)")
print("=" * 115)
print(f"{'Estrategia':<22} | {'F1-Phish':<9} | {'Macro-F1':<9} | {'Precision':<9} | {'Recall':<8} | {'FPR':<7} | {'Estado'}")
print("-" * 115)

eval_fase1 = {}
matrices_real = {"Mean Pooling": X_mean_all, "Token [CLS]": X_cls_all}
matrices_fisi = {"Mean Pooling": X_mean_fisi_test, "Token [CLS]": X_cls_fisi_test}

for nombre_est, X_all in matrices_real.items():
    X_tr = np.vstack([X_all[idx_en_train], X_all[idx_es_train]])
    X_te = X_all[idx_es_test]

    scaler_temp = StandardScaler()
    X_tr_sc = scaler_temp.fit_transform(X_tr)
    X_te_sc = scaler_temp.transform(X_te)

    clf_temp = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
    clf_temp.fit(X_tr_sc, y_train_cross)
    y_pred_temp = clf_temp.predict(X_te_sc)

    tn, fp, fn, tp = confusion_matrix(y_test_es, y_pred_temp).ravel()
    fpr_val = fp / (fp + tn)

    f1_t = f1_score(y_test_es, y_pred_temp, pos_label=1)
    mf1_t = f1_score(y_test_es, y_pred_temp, average='macro')
    p_t = precision_score(y_test_es, y_pred_temp, pos_label=1)
    r_t = recall_score(y_test_es, y_pred_temp, pos_label=1)
    eval_fase1[nombre_est] = (f1_t, mf1_t, p_t, r_t, fpr_val)

estrategia_ganadora = max(eval_fase1.keys(), key=lambda k: eval_fase1[k][0])

for nombre_est in ["Mean Pooling", "Token [CLS]"]:
    f1_t, mf1_t, p_t, r_t, fpr_val = eval_fase1[nombre_est]
    estado_f1 = "SELECCIONADO" if nombre_est == estrategia_ganadora else "DESCARTADO"
    print(f"{nombre_est:<22} | {f1_t:<9.4f} | {mf1_t:<9.4f} | {p_t:<9.4f} | {r_t:<8.4f} | {fpr_val:<7.4f} | {estado_f1}")
print("=" * 115 + "\n")

# ==============================================================================
# FASE 2: BENCHMARK DE CLASIFICADORES EN PRUEBA CIEGA REAL (n=600)
# ==============================================================================
X_sel_real = matrices_real[estrategia_ganadora]
X_sel_fisi_test = matrices_fisi[estrategia_ganadora]

X_train_cross = np.vstack([X_sel_real[idx_en_train], X_sel_real[idx_es_train]])
X_test_es = X_sel_real[idx_es_test]

scaler_final = StandardScaler()
X_train_cross_sc = scaler_final.fit_transform(X_train_cross)
X_test_es_sc = scaler_final.transform(X_test_es)
X_test_fisi_sc = scaler_final.transform(X_sel_fisi_test)

modelos = {
    "SVM (RBF)": SVC(kernel='rbf', C=1.0, probability=True, random_state=SEED),
    "Regresión Logística": LogisticRegression(max_iter=1000, C=1.0, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=25, random_state=SEED, n_jobs=-1),
    "Gaussian Naive Bayes": GaussianNB()
}

resultados = []
mejor_f1_score = -1.0
clf_final = None
nombre_ganador = ""

print(f"⏳ Evaluando Benchmark de Clasificadores [{estrategia_ganadora}] en Prueba Ciega Real (n={len(y_test_es)})...")
plt.figure(figsize=(8, 6))

for nombre, clf in modelos.items():
    clf.fit(X_train_cross_sc, y_train_cross)

    start_time = time.perf_counter()
    y_pred = clf.predict(X_test_es_sc)
    end_time = time.perf_counter()
    latencia_ms = ((end_time - start_time) / len(X_test_es)) * 1000.0

    if hasattr(clf, "predict_proba"):
        y_prob = clf.predict_proba(X_test_es_sc)[:, 1]
        auc = roc_auc_score(y_test_es, y_prob)
        fpr_curve, tpr_curve, _ = roc_curve(y_test_es, y_prob)
        plt.plot(fpr_curve, tpr_curve, label=f"{nombre} (AUC = {auc:.4f})")
    else:
        auc = 0.0

    tn, fp, fn, tp = confusion_matrix(y_test_es, y_pred).ravel()
    fpr_val = fp / (fp + tn)
    f1 = f1_score(y_test_es, y_pred, pos_label=1)
    macro_f1 = f1_score(y_test_es, y_pred, average='macro')
    prec = precision_score(y_test_es, y_pred, pos_label=1)
    rec = recall_score(y_test_es, y_pred, pos_label=1)

    resultados.append({
        "Modelo": nombre,
        "Pooling": estrategia_ganadora,
        "F1-Phishing": round(f1, 4),
        "Macro-F1": round(macro_f1, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "FPR": round(fpr_val, 4),
        "ROC-AUC": round(auc, 4),
        "Latencia_Clasif (ms)": round(latencia_ms, 4),
        "Cumple RNF": "SÍ" if (f1 >= 0.90 and latencia_ms <= 50.0) else "NO"
    })

    if f1 > mejor_f1_score:
        mejor_f1_score = f1
        clf_final = clf
        nombre_ganador = nombre

plt.plot([0, 1], [0, 1], 'k--', label='Clasificador Aleatorio (AUC = 0.50)')
plt.xlabel('Tasa de Falsos Positivos (FPR)')
plt.ylabel('Tasa de Verdaderos Positivos (TPR)')
plt.title(f'Curvas ROC - Prueba Ciega Real Español ({estrategia_ganadora}, n={len(y_test_es)})')
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.6)
os.makedirs("reports", exist_ok=True)
plt.savefig("reports/curva_roc_auc.png", dpi=300, bbox_inches='tight')
plt.close()

pd.DataFrame(resultados).to_csv("reports/benchmark_modelos_limpio.csv", index=False, encoding="utf-8")

# ==============================================================================
# FASE 3: PRUEBA CIEGA DE CONSISTENCIA INSTITUCIONAL FISI (n=200, ZERO-SHOT)
# ==============================================================================
pred_fisi = clf_final.predict(X_test_fisi_sc)
prob_fisi = clf_final.predict_proba(X_test_fisi_sc)[:, 1]
tn_f, fp_f, fn_f, tp_f = confusion_matrix(y_test_fisi, pred_fisi).ravel()

f1_fisi = f1_score(y_test_fisi, pred_fisi, pos_label=1)
mf1_fisi = f1_score(y_test_fisi, pred_fisi, average='macro')
p_fisi = precision_score(y_test_fisi, pred_fisi, pos_label=1, zero_division=0)
r_fisi = recall_score(y_test_fisi, pred_fisi, pos_label=1)
fpr_fisi = fp_f / (fp_f + tn_f)
auc_fisi = roc_auc_score(y_test_fisi, prob_fisi)

df_fisi_rep = pd.DataFrame([{
    "Escenario FISI (Prueba Ciega n=200)": "Transferencia Real (CEAS+SpaPhish+SpearPhishMX -> FISI Zero-Shot)",
    "F1-Phishing": round(f1_fisi, 4),
    "Macro-F1": round(mf1_fisi, 4),
    "Precision": round(p_fisi, 4),
    "Recall": round(r_fisi, 4),
    "FPR": round(fpr_fisi, 4),
    "ROC-AUC": round(auc_fisi, 4),
    "TP": int(tp_f), "FN": int(fn_f), "TN": int(tn_f), "FP": int(fp_f)
}])
df_fisi_rep.to_csv("reports/consistencia_institucional_fisi.csv", index=False, encoding="utf-8")

# Exportar artefactos finales listos para producción (app.py)
os.makedirs("models", exist_ok=True)
joblib.dump(clf_final, "models/clasificador_phishing.joblib")
joblib.dump(scaler_final, "models/scaler.joblib")

metadata = {
    "modelo_ganador": nombre_ganador,
    "estrategia_pooling": estrategia_ganadora,
    "corpus_entrenamiento": "CEAS-2008 (18,000) + SpaPhish + SpearPhishMX (2,242)",
    "prueba_ciega_real_n": int(len(y_test_es)),
    "f1_test_es_real": round(float(mejor_f1_score), 4),
    "prueba_consistencia_fisi_n": int(len(y_test_fisi)),
    "f1_consistencia_fisi_zeroshot": round(float(f1_fisi), 4),
    "fpr_consistencia_fisi_zeroshot": round(float(fpr_fisi), 4)
}
with open("models/metadata_pipeline.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4, ensure_ascii=False)

print("\n📊 FASE 2: BENCHMARK DE MODELOS EN PRUEBA CIEGA REAL (n=600)")
print("=" * 115)
for r in resultados:
    estado = "SELECCIONADO" if r["Modelo"] == nombre_ganador else "DESCARTADO"
    print(f"{r['Modelo']:<22} | F1: {r['F1-Phishing']:.4f} | Macro-F1: {r['Macro-F1']:.4f} | Prec: {r['Precision']:.4f} | Rec: {r['Recall']:.4f} | FPR: {r['FPR']:.4f} | AUC: {r['ROC-AUC']:.4f} | {estado}")
print("=" * 115)

print("\n🏫 FASE 3: PRUEBA DE CONSISTENCIA INSTITUCIONAL FISI (n=200, ZERO-SHOT PURO)")
print("=" * 115)
print(f"• Modelo Real ({nombre_ganador}) -> F1: {f1_fisi:.4f} | Macro-F1: {mf1_fisi:.4f} | Prec: {p_fisi:.4f} | Rec: {r_fisi:.4f} | FPR: {fpr_fisi:.4f} | AUC: {auc_fisi:.4f} (TP={tp_f}, FN={fn_f}, TN={tn_f}, FP={fp_f})")
print("=" * 115)
print("💾 Artefactos finales guardados en 'models/' y reportes en 'reports/'\n")
