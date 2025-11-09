import os
from huggingface_hub import hf_hub_download

REPO_ID = "esteban7856/respiratorio-beto"
REVISION = "main"  
_ = hf_hub_download(REPO_ID, "label_mapping.json", revision=REVISION, token=os.getenv("HF_TOKEN"))
_ = hf_hub_download(REPO_ID, "best_model.pt",      revision=REVISION, token=os.getenv("HF_TOKEN"))

# Precaliento del beto 
from transformers import AutoModel
from model.model import TOKENIZER_ID
AutoModel.from_pretrained(TOKENIZER_ID)
print("prewarm listo")
