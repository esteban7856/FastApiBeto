# app/main.py
from fastapi import FastAPI
from pydantic import BaseModel
import os, json, re, torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from model.model import BETO_LSTM, TOKENIZER_ID
from app.utils.synonym_dict import synonym_dict, normalize_text
from fastapi.middleware.cors import CORSMiddleware

#=== configuracion del cors === 
app = FastAPI(title="Prediagnóstico Médico")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== Configuración del modelo en Hugging Face =====
REPO_ID    = "esteban7856/respiratorio-beto"
REVISION   = "main"           # o "main"
MODEL_FILE = "best_model.pt"
LMAP_FILE  = "label_mapping.json"
HF_TOKEN   = os.getenv("HF_TOKEN")  # opcional si el repo es público

# ===== Hiperparámetros de inferencia =====
MAX_LEN   = 64
THRESHOLD = 0.55  # ajusta tras validar

# ===== Descarga artefactos del Hub =====
model_path = hf_hub_download(REPO_ID, MODEL_FILE, revision=REVISION, token=HF_TOKEN)
lmap_path  = hf_hub_download(REPO_ID, LMAP_FILE,  revision=REVISION, token=HF_TOKEN)

with open(lmap_path, "r", encoding="utf-8") as f:
    id2label = {int(k): v for k, v in json.load(f).items()}
NUM_CLASSES = len(id2label)

# ===== Carga tokenizer y modelo =====
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = BETO_LSTM(hidden_dim=256, bidirectional=True, num_classes=NUM_CLASSES, freeze_bert=True)
state = torch.load(model_path, map_location="cpu")
model.load_state_dict(state)
model.to(device).eval()

# ===== FastAPI =====
app = FastAPI(title="Prediagnóstico Médico")

class InputText(BaseModel):
    texto: str

# --- Limpieza de saludos / fillers ---
GREET_PATTERNS = [
    r"^\s*hola[!,.\s]*", r"^\s*buenos dias[!,.\s]*", r"^\s*buenas tardes[!,.\s]*",
    r"^\s*buenas noches[!,.\s]*", r"^\s*buen dia[!,.\s]*"
]
def strip_greetings(text: str) -> str:
    t = text.lower()
    for pat in GREET_PATTERNS:
        t = re.sub(pat, "", t)
    return re.sub(r"\s{2,}", " ", t).strip()

# --- Conjunto de síntomas canónicos (guardarraíl de producción) ---
RESP_SYMPTOMS = {
    "fiebre", "alzas térmicas", "tos seca", "tos con expectoración", "tos productiva",
    "disnea", "dificultad para respirar", "sibilancias", "rinorrea", "congestión nasal",
    "dolor torácico", "taquipnea", "retracción intercostal", "cianosis",
    "odinofagia", "hiporexia", "somnolienta", "malestar general"
}
def contains_symptom(text: str) -> bool:
    for term in RESP_SYMPTOMS:
        if re.search(rf"\b{re.escape(term)}\b", text):
            return True
    if re.search(r"\btos\b", text):
        return True
    return False

@app.post("/predict")
def predict(data: InputText):
    texto_original = data.texto

    # 1) Normalización igual que en entrenamiento + quitar saludos
    texto_norm = normalize_text(texto_original.lower(), synonym_dict)
    texto_proc = strip_greetings(texto_norm)

    # 2) Tokenización
    inputs = tokenizer(
        texto_proc,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LEN
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 3) Inferencia (logits -> softmax aquí)
    with torch.no_grad():
        logits = model(inputs["input_ids"], inputs["attention_mask"])
      # probs: tensor shape [1, num_classes]
        probs = torch.softmax(logits, dim=1)[0].cpu()

    pmax, pred = torch.max(probs, dim=0)
    final_pred = int(pred.item())
    final_conf = float(pmax.item())

    # 4) Regla práctica: si hay síntomas, evita 3 ("No enfermedad")
    if contains_symptom(texto_proc):
        if final_pred == 3 or final_conf < THRESHOLD:
            probs012 = probs[:3]  # clases 0,1,2
            best012 = int(torch.argmax(probs012).item())
            final_pred = best012
            final_conf = float(probs012[best012].item())
    else:
        if final_pred != 3 and final_conf < THRESHOLD:
            final_pred = 3

    return {
        "texto_original": texto_original,
        "texto_normalizado": texto_proc,
        "diagnóstico": id2label[final_pred],
        "confianza": round(final_conf, 3)
    }

@app.get("/health")
def health():
    return {
        "status": "ok",
        "num_classes": NUM_CLASSES,
        "labels": id2label,
        "device": str(device),
        "repo": {"id": REPO_ID, "rev": REVISION}
    }
