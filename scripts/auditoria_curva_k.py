import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

SEEDS = [42, 123, 777, 999, 2024]
N_BOOTSTRAP = 2000

print("=" * 115)
print("📊 AUDITORÍA DE CURVA K-SAMPLES: BENCHMARK DE TRES BRAZOS + MCNEMAR Y BOOTSTRAP PAREADO")
print("=" * 115)

# 1. Cargar corpus limpio y embeddings Mean Pooling
df = pd.read_csv("data/processed/corpus_unificado_limpio.csv", encoding="utf-8")
X_mean = np.load("data/processed/X_mean_limpio.npy")

idx_en_train = df[df['particion'] == 'train_en'].index.values
idx_es_train = df[df['particion'] == 'train_es'].index.values
idx_es_test = df[df['particion'] == 'test_es'].index.values

X_en, y_en = X_mean[idx_en_train], df.loc[idx_en_train, 'etiqueta'].values
X_es_pool, y_es_pool = X_mean[idx_es_train], df.loc[idx_es_train, 'etiqueta'].values
X_es_test, y_es_test = X_mean[idx_es_test], df.loc[idx_es_test, 'etiqueta'].values

# Textos crudos convertidos a dtype=object estándar (compatible con pandas 3.0+)
textos_all = np.asarray(
    (df['asunto'].fillna('') + " " + df['cuerpo'].fillna('')).str.strip().tolist(),
    dtype=object
)
txt_es_pool = textos_all[idx_es_train]
txt_es_test = textos_all[idx_es_test]

max_k = len(X_es_pool)
print(f"🔹 Entrenamiento base Inglés (train_en) : {len(X_en)} muestras")
print(f"🔹 Pool muestreo Español (train_es)     : {max_k} muestras (SpaPhish + SpearPhishMX)")
print(f"🔹 Prueba ciega fija Español (test_es)  : {len(X_es_test)} muestras (300 Phishing / 300 HAM)\n")

K_VALUES = [0, 50, 100, 150, 200, 250, 500, 1000, 1500, max_k]
K_VALUES = sorted(list(set([k for k in K_VALUES if k <= max_k])))
print(f"📋 Puntos K evaluados: {K_VALUES}\n")


def prueba_mcnemar_exacta(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> tuple[int, int, float]:
    """Calcula discordancias (b: A acierta / B falla, c: A falla / B acierta) y p-value exacto binomial."""
    acierto_a = (pred_a == y_true)
    acierto_b = (pred_b == y_true)
    b = int(np.sum(acierto_a & (~acierto_b)))
    c = int(np.sum((~acierto_a) & acierto_b))
    n_disc = b + c
    if n_disc == 0:
        return b, c, 1.0
    p_val = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative='two-sided').pvalue)
    return b, c, p_val


def bootstrap_pareado_f1(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42
) -> tuple[float, float, float]:
    """Calcula diferencia observada Delta F1 (A - B) e intervalo de confianza al 95% por bootstrap pareado."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f1_a_obs = f1_score(y_true, pred_a, pos_label=1)
    f1_b_obs = f1_score(y_true, pred_b, pos_label=1)
    delta_obs = f1_a_obs - f1_b_obs

    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        deltas[i] = f1_score(yt, pred_a[idx], pos_label=1, zero_division=0) - \
                    f1_score(yt, pred_b[idx], pos_label=1, zero_division=0)

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    return float(delta_obs), float(ci_low), float(ci_high)


# Estructuras de almacenamiento
res_cross = {k: {"f1": [], "macro_f1": [], "acc": [], "prec": [], "rec": []} for k in K_VALUES}
res_mono_xlmr = {k: {"f1": [], "macro_f1": [], "acc": [], "prec": [], "rec": []} for k in K_VALUES if k > 0}
res_mono_tfidf = {k: {"f1": [], "macro_f1": [], "acc": [], "prec": [], "rec": []} for k in K_VALUES if k > 0}

predicciones_seed42_cross = {}
predicciones_seed42_mono = {}
predicciones_seed42_tfidf = {}

for k in K_VALUES:
    for seed in SEEDS:
        np.random.seed(seed)

        if k == 0:
            X_es_k = np.empty((0, X_en.shape[1]), dtype=X_en.dtype)
            y_es_k = np.empty((0,), dtype=y_en.dtype)
            txt_es_k = np.empty((0,), dtype=object)
        elif k >= max_k:
            X_es_k = X_es_pool
            y_es_k = y_es_pool
            txt_es_k = txt_es_pool
        else:
            idx_sub, _ = train_test_split(
                np.arange(max_k),
                train_size=k,
                stratify=y_es_pool,
                random_state=seed
            )
            X_es_k = X_es_pool[idx_sub]
            y_es_k = y_es_pool[idx_sub]
            txt_es_k = txt_es_pool[idx_sub]

        # ----------------------------------------------------------------------
        # BRAZO 1: CROSS-LINGUAL (18,000 EN + k ES) -> Mean Pooling + SVM RBF
        # ----------------------------------------------------------------------
        X_tr_cross = np.vstack([X_en, X_es_k]) if k > 0 else X_en
        y_tr_cross = np.concatenate([y_en, y_es_k]) if k > 0 else y_en

        sc_cross = StandardScaler()
        X_tr_cross_sc = sc_cross.fit_transform(X_tr_cross)
        X_te_cross_sc = sc_cross.transform(X_es_test)

        clf_cross = SVC(kernel='rbf', C=1.0, random_state=seed)
        clf_cross.fit(X_tr_cross_sc, y_tr_cross)
        pred_cross = clf_cross.predict(X_te_cross_sc)

        res_cross[k]["f1"].append(f1_score(y_es_test, pred_cross, pos_label=1))
        res_cross[k]["macro_f1"].append(f1_score(y_es_test, pred_cross, average='macro'))
        res_cross[k]["acc"].append(accuracy_score(y_es_test, pred_cross))
        res_cross[k]["prec"].append(precision_score(y_es_test, pred_cross, pos_label=1, zero_division=0))
        res_cross[k]["rec"].append(recall_score(y_es_test, pred_cross, pos_label=1, zero_division=0))

        if seed == 42:
            predicciones_seed42_cross[k] = pred_cross

        # ----------------------------------------------------------------------
        # BRAZO 2 y BRAZO 3: MONO-ESPAÑOL (Solo k ES, requiere k > 0)
        # ----------------------------------------------------------------------
        if k > 0:
            # Brazo 2: Mono-Español XLM-R (Mean Pooling) + SVM RBF
            sc_mono = StandardScaler()
            X_tr_mono_sc = sc_mono.fit_transform(X_es_k)
            X_te_mono_sc = sc_mono.transform(X_es_test)

            clf_mono = SVC(kernel='rbf', C=1.0, random_state=seed)
            clf_mono.fit(X_tr_mono_sc, y_es_k)
            pred_mono = clf_mono.predict(X_te_mono_sc)

            res_mono_xlmr[k]["f1"].append(f1_score(y_es_test, pred_mono, pos_label=1))
            res_mono_xlmr[k]["macro_f1"].append(f1_score(y_es_test, pred_mono, average='macro'))
            res_mono_xlmr[k]["acc"].append(accuracy_score(y_es_test, pred_mono))
            res_mono_xlmr[k]["prec"].append(precision_score(y_es_test, pred_mono, pos_label=1, zero_division=0))
            res_mono_xlmr[k]["rec"].append(recall_score(y_es_test, pred_mono, pos_label=1, zero_division=0))

            if seed == 42:
                predicciones_seed42_mono[k] = pred_mono

            # Brazo 3: Línea Base A (TF-IDF + Regresión Logística)
            vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
            X_tr_tf = vec.fit_transform(txt_es_k)
            X_te_tf = vec.transform(txt_es_test)

            clf_tf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
            clf_tf.fit(X_tr_tf, y_es_k)
            pred_tf = clf_tf.predict(X_te_tf)

            res_mono_tfidf[k]["f1"].append(f1_score(y_es_test, pred_tf, pos_label=1))
            res_mono_tfidf[k]["macro_f1"].append(f1_score(y_es_test, pred_tf, average='macro'))
            res_mono_tfidf[k]["acc"].append(accuracy_score(y_es_test, pred_tf))
            res_mono_tfidf[k]["prec"].append(precision_score(y_es_test, pred_tf, pos_label=1, zero_division=0))
            res_mono_tfidf[k]["rec"].append(recall_score(y_es_test, pred_tf, pos_label=1, zero_division=0))

            if seed == 42:
                predicciones_seed42_tfidf[k] = pred_tf

# ==============================================================================
# TABLA 1: RESUMEN COMPARATIVO DE TRES BRAZOS (MEDIA ± DE SOBRE 5 SEMILLAS)
# ==============================================================================
filas_curva = []
print(f"📌 TABLA 1: BENCHMARK DE TRES BRAZOS EN PRUEBA CIEGA REAL (n={len(y_es_test)}, 5 SEMILLAS)")
print("=" * 115)
print(f"{'k ES':<6} | {'Cross-Lingual F1 (%)':<23} | {'Mono-ES XLM-R F1 (%)':<23} | {'Mono-ES TF-IDF F1 (%)':<23} | {'ΔF1 vs Mono'}")
print("-" * 115)

for k in K_VALUES:
    c_f1_m = np.mean(res_cross[k]["f1"]) * 100
    c_f1_s = np.std(res_cross[k]["f1"]) * 100
    c_mf1_m = np.mean(res_cross[k]["macro_f1"]) * 100

    if k == 0:
        m_str = "N/A (Zero-Shot)"
        t_str = "N/A (Zero-Shot)"
        delta_str = "Baseline 0-shot"
        m_f1_m, m_f1_s, t_f1_m, t_f1_s = np.nan, np.nan, np.nan, np.nan
    else:
        m_f1_m = np.mean(res_mono_xlmr[k]["f1"]) * 100
        m_f1_s = np.std(res_mono_xlmr[k]["f1"]) * 100
        t_f1_m = np.mean(res_mono_tfidf[k]["f1"]) * 100
        t_f1_s = np.std(res_mono_tfidf[k]["f1"]) * 100
        m_str = f"{m_f1_m:6.2f}% ± {m_f1_s:4.2f}%"
        t_str = f"{t_f1_m:6.2f}% ± {t_f1_s:4.2f}%"
        delta_str = f"{(c_f1_m - m_f1_m):+6.2f} pp"

    print(f"{k:<6} | {c_f1_m:6.2f}% ± {c_f1_s:4.2f}%       | {m_str:<23} | {t_str:<23} | {delta_str}")

    filas_curva.append({
        "k_samples": k,
        "cross_f1_mean": round(c_f1_m, 4),
        "cross_f1_std": round(c_f1_s, 4),
        "cross_macro_f1_mean": round(c_mf1_m, 4),
        "mono_xlmr_f1_mean": round(m_f1_m, 4) if k > 0 else None,
        "mono_xlmr_f1_std": round(m_f1_s, 4) if k > 0 else None,
        "mono_tfidf_f1_mean": round(t_f1_m, 4) if k > 0 else None,
        "mono_tfidf_f1_std": round(t_f1_s, 4) if k > 0 else None,
        "ganancia_cross_vs_mono_pp": round(c_f1_m - m_f1_m, 4) if k > 0 else None
    })

print("=" * 115)

# ==============================================================================
# TABLA 2: PRUEBAS ESTADÍSTICAS PAREADAS (MCNEMAR + BOOTSTRAP IC 95%)
# ==============================================================================
filas_stats = []
print("\n🧪 TABLA 2: PRUEBAS ESTADÍSTICAS PAREADAS (CROSS-LINGUAL vs. MONO-ESPAÑOL XLM-R, SEED=42)")
print("=" * 115)
print(f"{'k ES':<6} | {'b (Cross+/Mono-)':<17} | {'c (Cross-/Mono+)':<17} | {'McNemar p-val':<14} | {'ΔF1 (IC 95% Bootstrap)':<26} | {'Significativo'}")
print("-" * 115)

for k in K_VALUES:
    if k == 0:
        continue
    p_c = predicciones_seed42_cross[k]
    p_m = predicciones_seed42_mono[k]
    p_t = predicciones_seed42_tfidf[k]
    b, c, p_val = prueba_mcnemar_exacta(y_es_test, p_c, p_m)
    delta_f1, ci_low, ci_high = bootstrap_pareado_f1(y_es_test, p_c, p_m, n_boot=N_BOOTSTRAP, seed=42)
    b_tf, c_tf, p_val_tf = prueba_mcnemar_exacta(y_es_test, p_c, p_t)
    sig = "SÍ (p < 0.05)" if p_val < 0.05 else "NO (p ≥ 0.05)"

    print(f"{k:<6} | {b:<17} | {c:<17} | {p_val:<14.4e} | {delta_f1*100:+6.2f} pp [{ci_low*100:+5.2f}, {ci_high*100:+5.2f}] | {sig}")

    filas_stats.append({
        "k_samples": k,
        "mcnemar_b_cross_wins": b,
        "mcnemar_c_mono_wins": c,
        "mcnemar_p_value": p_val,
        "delta_f1_seed42": round(delta_f1, 4),
        "bootstrap_ci95_low": round(ci_low, 4),
        "bootstrap_ci95_high": round(ci_high, 4),
        "significativo_alpha_005": sig,
        "mcnemar_p_vs_tfidf": p_val_tf
    })

print("=" * 115)

os.makedirs("reports", exist_ok=True)
pd.DataFrame(filas_curva).to_csv("reports/resultados_curva_k_dos_brazos.csv", index=False, encoding="utf-8")
pd.DataFrame(filas_stats).to_csv("reports/pruebas_estadisticas_mcnemar_bootstrap.csv", index=False, encoding="utf-8")

# ==============================================================================
# GRÁFICA COMPARATIVA DE CURVA DE APRENDIZAJE FEW-SHOT (3 BRAZOS)
# ==============================================================================
plt.figure(figsize=(10.5, 6))

k_all = [r["k_samples"] for r in filas_curva]
y_cross = [r["cross_f1_mean"] for r in filas_curva]
e_cross = [r["cross_f1_std"] for r in filas_curva]

k_pos = [r["k_samples"] for r in filas_curva if r["k_samples"] > 0]
y_mono_x = [r["mono_xlmr_f1_mean"] for r in filas_curva if r["k_samples"] > 0]
e_mono_x = [r["mono_xlmr_f1_std"] for r in filas_curva if r["k_samples"] > 0]
y_mono_t = [r["mono_tfidf_f1_mean"] for r in filas_curva if r["k_samples"] > 0]
e_mono_t = [r["mono_tfidf_f1_std"] for r in filas_curva if r["k_samples"] > 0]

plt.errorbar(k_all, y_cross, yerr=e_cross, fmt='-o', linewidth=2.2, color='#1E3A8A', ecolor='#93C5FD', capsize=4, label='Cross-Lingual (18k EN + k ES) [XLM-R Mean + SVM]')
plt.errorbar(k_pos, y_mono_x, yerr=e_mono_x, fmt='--s', linewidth=2.0, color='#047857', ecolor='#6EE7B7', capsize=4, label='Mono-Español (Solo k ES) [XLM-R Mean + SVM]')
plt.errorbar(k_pos, y_mono_t, yerr=e_mono_t, fmt=':^', linewidth=1.8, color='#B45309', ecolor='#FCD34D', capsize=4, label='Línea Base Clásica (Solo k ES) [TF-IDF + Reg. Logística]')

plt.title(f'Curva de Aprendizaje Few-Shot: Transferencia Cross-Lingual vs. Mono-Español (n={len(y_es_test)})', fontsize=11.5, fontweight='bold', pad=14)
plt.xlabel('Número de muestras de entrenamiento en Español (k)', fontsize=10)
plt.ylabel('F1-Score Clase Phishing en Prueba Ciega (%)', fontsize=10)
plt.xticks(k_all, rotation=30)
plt.grid(True, linestyle='--', alpha=0.55)
plt.legend(loc='lower right', fontsize=9)
plt.tight_layout()

plt.savefig("reports/curva_k_dos_brazos.png", dpi=300)
plt.close()

print("\n💾 Reportes guardados en 'reports/resultados_curva_k_dos_brazos.csv' y 'reports/pruebas_estadisticas_mcnemar_bootstrap.csv'")
print("📈 Gráfica guardada en 'reports/curva_k_dos_brazos.png'\n")
