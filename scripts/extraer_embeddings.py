import os
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(os.cpu_count() or 4)

print("🚀 Iniciando extracción semántica vectorial optimizada (Memmap en disco)...")

df_real = pd.read_csv("data/processed/corpus_unificado_limpio.csv", encoding="utf-8")
df_fisi = pd.read_csv("data/processed/fisi_consistencia_test.csv", encoding="utf-8")

MODEL_NAME = "xlm-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()

for param in model.parameters():
    param.requires_grad = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"🖥️ Dispositivo activo: {device} | Hilos CPU: {torch.get_num_threads()}")

os.makedirs("data/processed", exist_ok=True)


def extraer_y_guardar_memmap(textos: list[str], ruta_mean: str, ruta_cls: str, desc: str, batch_size: int = 32):
    n = len(textos)
    mm_mean = np.lib.format.open_memmap(ruta_mean, mode='w+', dtype=np.float32, shape=(n, 768))
    mm_cls = np.lib.format.open_memmap(ruta_cls, mode='w+', dtype=np.float32, shape=(n, 768))

    for i in tqdm(range(0, n, batch_size), desc=desc):
        lote = textos[i:i + batch_size]
        inputs = tokenizer(
            lote,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)

        with torch.inference_mode():
            outputs = model(**inputs)
            attention_mask = inputs['attention_mask'].unsqueeze(-1)
            token_embeddings = outputs.last_hidden_state

            sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
            sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
            mm_mean[i:i + len(lote)] = (sum_embeddings / sum_mask).cpu().numpy()
            mm_cls[i:i + len(lote)] = token_embeddings[:, 0, :].cpu().numpy()

    mm_mean.flush()
    mm_cls.flush()
    return mm_mean.shape


textos_real = (df_real['asunto'].fillna('') + " " + df_real['cuerpo'].fillna('')).str.strip().tolist()
shape_real = extraer_y_guardar_memmap(
    textos_real,
    "data/processed/X_mean_limpio.npy",
    "data/processed/X_cls_limpio.npy",
    f"⏳ Corpus Real ({len(textos_real):,})"
)

textos_fisi = (df_fisi['asunto'].fillna('') + " " + df_fisi['cuerpo'].fillna('')).str.strip().tolist()
shape_fisi = extraer_y_guardar_memmap(
    textos_fisi,
    "data/processed/X_mean_fisi.npy",
    "data/processed/X_cls_fisi.npy",
    f"⏳ Corpus FISI ({len(textos_fisi):,})"
)

print("\n" + "=" * 75)
print("✅ EXTRACCIÓN VECTORIAL FINALIZADA Y GUARDADA EN DISCO AL 100 %")
print(f"• X_mean_limpio.npy / X_cls_limpio.npy : {shape_real}")
print(f"• X_mean_fisi.npy   / X_cls_fisi.npy   : {shape_fisi}")
print("=" * 75)
