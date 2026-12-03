import json
import os
import spacy
from src.evaluation.metrics import evaluar_predicciones

LEXICON_POS = {
    "bueno", "buena", "buenos", "buenas", "excelente", "delicioso", "deliciosa",
    "rico", "rica", "riquísimo", "riquísima", "espectacular", "increíble",
    "genial", "perfecto", "perfecta", "amable", "amables", "atento", "atenta",
    "rápido", "rápida", "limpio", "limpia", "agradable", "acogedor", "acogedora",
    "fresco", "fresca", "barato", "barata", "económico", "económica", "abundante",
    "generoso", "generosa", "recomendable", "encantar", "recomendar", "disfrutar",
    "maravilloso", "maravillosa", "sabroso", "sabrosa", "exquisito", "exquisita",
    "impecable", "cordial", "accesible", "razonable", "variado", "variada"
}

LEXICON_NEG = {
    "malo", "mala", "malos", "malas", "pésimo", "pésima", "horrible", "terrible",
    "caro", "cara", "carísimo", "carísima", "costoso", "costosa", "lento", "lenta",
    "frío", "fría", "sucio", "sucia", "desagradable", "grosero", "grosera",
    "antipático", "antipática", "seco", "seca", "salado", "salada", "crudo", "cruda",
    "duro", "dura", "pequeño", "pequeña", "escaso", "escasa", "ruidoso", "ruidosa",
    "incómodo", "incómoda", "decepcionante", "nefasto", "nefasta", "tardar",
    "esperar", "quemado", "quemada", "insípido", "insípida", "viejo", "vieja"
}

LEXICON_NEU = {
    "normal", "regular", "aceptable", "estándar", "correcto", "correcta", "típico", "típica"
}

NEGACIONES = {"no", "nunca", "jamás", "tampoco", "nada"}

MAPA_CATEGORIAS = [
    ({"vino", "vinos", "cerveza", "cervezas", "copa", "copas", "bebida", "bebidas",
      "café", "té", "jugo", "zumo", "refresco", "cóctel", "sangría", "agua"}, "DRINKS#QUALITY"),
    ({"carta de vinos", "variedad de vinos", "selección de vinos"}, "DRINKS#STYLE_OPTIONS"),
    ({"precio", "precios", "cuenta", "costo", "valor", "factura", "euro", "euros", "pesos"}, "FOOD#PRICES"),
    ({"ración", "raciones", "porción", "porciones", "cantidad", "carta", "menú", "variedad", "opciones"}, "FOOD#STYLE_OPTIONS"),
    ({"comida", "plato", "platos", "carne", "pescado", "postre", "postres", "ensalada",
      "pasta", "pizza", "paella", "tapas", "tapa", "sabor", "cocina", "pan", "arroz",
      "salsa", "hamburguesa", "sushi", "marisco", "entrada", "entrante", "calidad"}, "FOOD#QUALITY"),
    ({"servicio", "atención", "personal", "mesero", "meseros", "camarero", "camareros",
      "mozo", "mozos", "dueño", "chef", "cocinero", "trato", "espera"}, "SERVICE#GENERAL"),
    ({"ambiente", "local", "lugar", "decoración", "música", "terraza", "salón",
      "baño", "baños", "mesa", "mesas", "silla", "sillas", "vista", "vistas", "espacio"}, "AMBIENCE#GENERAL"),
    ({"ubicación", "zona", "barrio", "centro", "estacionamiento", "aparcamiento", "acceso"}, "LOCATION#GENERAL"),
]

def inferir_categoria(target_texto: str) -> str:
    t_low = target_texto.lower()
    palabras = set(t_low.split())
    for claves, categoria in MAPA_CATEGORIAS:
        if any(c in t_low for c in claves if " " in c) or (palabras & claves):
            return categoria
    return "RESTAURANT#GENERAL"

def obtener_polaridad(token_opinion) -> str | None:
    lema = token_opinion.lemma_.lower()
    forma = token_opinion.text.lower()
    pol = None
    if lema in LEXICON_POS or forma in LEXICON_POS:
        pol = "positive"
    elif lema in LEXICON_NEG or forma in LEXICON_NEG:
        pol = "negative"
    elif lema in LEXICON_NEU or forma in LEXICON_NEU:
        pol = "neutral"

    if pol is None:
        return None

    tiene_negacion = any(
        child.text.lower() in NEGACIONES or child.lemma_.lower() in NEGACIONES
        for child in token_opinion.children
    )
    if not tiene_negacion and token_opinion.head != token_opinion:
        tiene_negacion = any(
            child.text.lower() in NEGACIONES for child in token_opinion.head.children
        )

    if tiene_negacion:
        if pol == "positive":
            return "negative"
        if pol == "negative":
            return "positive"
    return pol

def expandir_span_nominal(token_sustantivo, doc, texto_original: str) -> str:
    indices = [token_sustantivo.i]
    for child in token_sustantivo.children:
        if child.dep_ in {"compound", "nmod", "flat"} and abs(child.i - token_sustantivo.i) <= 2:
            indices.extend(t.i for t in child.subtree)
    ini = doc[min(indices)].idx
    fin = doc[max(indices)].idx + len(doc[max(indices)].text)
    span = texto_original[ini:fin].strip()
    return span if span in texto_original else token_sustantivo.text

def extraer_opiniones_reglas(doc, texto_original: str) -> list[dict]:
    opiniones = []
    vistos = set()

    for token in doc:
        if token.pos_ in {"NOUN", "PROPN"}:
            for child in token.children:
                if child.dep_ == "amod":
                    pol = obtener_polaridad(child)
                    if pol:
                        target = expandir_span_nominal(token, doc, texto_original)
                        cat = inferir_categoria(target)
                        clave = (target.lower(), cat, pol)
                        if clave not in vistos:
                            vistos.add(clave)
                            opiniones.append({"target": target, "category": cat, "polarity": pol})

        pol = obtener_polaridad(token)
        if pol and token.pos_ in {"ADJ", "VERB"}:
            sujetos = [c for c in token.children if c.dep_ in {"nsubj", "obj"} and c.pos_ in {"NOUN", "PROPN"}]
            for suj in sujetos:
                target = expandir_span_nominal(suj, doc, texto_original)
                cat = inferir_categoria(target)
                clave = (target.lower(), cat, pol)
                if clave not in vistos:
                    vistos.add(clave)
                    opiniones.append({"target": target, "category": cat, "polarity": pol})

    return opiniones

def main():
    nlp = spacy.load("es_core_news_md")

    with open("data/processed/val_split.json", "r", encoding="utf-8") as f:
        val_data = json.load(f)
    with open("data/processed/catalogos.json", "r", encoding="utf-8") as f:
        catalogos = json.load(f)

    predicciones = []
    for item in val_data:
        doc = nlp(item["texto"])
        ops = extraer_opiniones_reglas(doc, item["texto"])
        predicciones.append({
            "sentence_id": item["sentence_id"],
            "texto": item["texto"],
            "opiniones": ops
        })

    metricas = evaluar_predicciones(val_data, predicciones, catalogos)
    print("=== RESULTADOS BASELINE DE REGLAS (VALIDACIÓN) ===")
    for k, v in metricas.items():
        print(f"  {k}: {v}")

    os.makedirs("results", exist_ok=True)
    with open("results/val_baseline_rules.json", "w", encoding="utf-8") as f:
        json.dump({"metricas": metricas, "predicciones": predicciones}, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
