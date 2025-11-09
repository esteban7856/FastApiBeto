import re

synonym_dict = {
    "rinorrea": ["mocos como agua", "agua en la nariz", "nariz mocosa", "goteo de mocos como agua"],
    "fiebre": ["temperatura alta", "calor", "alta temperatura", "calor intenso"],
    "tos seca esporadica": ["tos espontanea", "a veces tos"],
    "tos con expectoración": ["tos con flema", "tos con moco", "tos con expectoración"],
    "alzas térmicas": ["temperaturas altas", "calor intenso"],
    "piel pálida": ["piel pálida"],
    "piel y mucosas pálidas": ["mucosas pálidas"],
    "disnea": ["dificultad para respirar", "respiración rápida", "respiración difícil", "respiración dificultada"],
    "somnolienta": ["cansancio", "sueño", "agotado"],
    "cefalea": ["dolor de cabeza", "dolor de cabeza intenso", "dolor de cabeza severo", "dolor de cabeza fuerte"],
    "tos seca sin secreciones": ["tos sin flema", "tos irritativa"],
    "tos seca": ["tos seca sin secreciones"],
    "hiporexia": ["rechaza alimentos", "no quiere comer", "no quiere lactar", "no tiene apetito"],
    "disfonía": ["dificultad para hablar", "habla con dificultad", "ronco", "voz ronca"],
    "malestar general": ["malestar", "no se siente bien", "malestar generalizado"],
    "aumento de frecuencia respiratoria": ["frecuencia respiratoria aumentada", "respiración rápida", "respiración difícil"],
    "sibilancias": ["silbido al respirar", "sonido al respirar", "respiración con silbido", "resoplido", "silbido"],
    "astenica": ["sensación de debilidad", "falta de energía", "cansancio"],
    "eructos fétidos": ["eructos de mal olor", "eructos fuertes", "eructos intensos"],
    "febril": ["temperatura alta", "calor corporal"],
}

def normalize_text(text: str, synonym_dict: dict) -> str:
    text = text.lower()
    replacements = []
    for medical_term, synonyms in synonym_dict.items():
        if re.search(r'\b' + re.escape(medical_term) + r'\b', text, re.IGNORECASE):
            continue
        for synonym in synonyms:
            if synonym.lower() != medical_term.lower():
                replacements.append((synonym, medical_term))

    replacements.sort(key=lambda x: len(x[0]), reverse=True)

    for synonym, medical_term in replacements:
        pattern = r'\b' + re.escape(synonym) + r'\b'
        text = re.sub(pattern, medical_term, text, flags=re.IGNORECASE)

    return text
