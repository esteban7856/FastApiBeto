from huggingface_hub import HfApi, create_repo, upload_file
import os

REPO_ID = "esteban7856/respiratorio-beto" 
TOKEN   = os.getenv("HF_TOKEN")

if not TOKEN or not TOKEN.startswith("hf_"):
    raise SystemExit("Falta HF_TOKEN en el entorno")

api = HfApi()
# Crea el repo si no existe (privado)
try:
    api.repo_info(REPO_ID, repo_type="model", token=TOKEN)
    print(f"Repo {REPO_ID} ya existe.")
except Exception:
    create_repo(repo_id=REPO_ID, private=True, repo_type="model", token=TOKEN)
    print(f"Repo {REPO_ID} creado.")

# Sube SOLO estos dos archivos
files = [
    ("saved_model/best_model.pt", "best_model.pt"),
    ("saved_model/label_mapping.json", "label_mapping.json"),
]
for src, dst in files:
    print(f"Subiendo {src} → {dst}")
    upload_file(
        path_or_fileobj=src,
        path_in_repo=dst,
        repo_id=REPO_ID,
        repo_type="model",
        token=TOKEN,
    )
print("Listo: modelo y mapping subidos.")
