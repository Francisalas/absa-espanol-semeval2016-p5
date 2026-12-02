import json
import os
import xml.etree.ElementTree as ET
from collections import Counter
from sklearn.model_selection import train_test_split

# Rutas exactas en tu Google Drive
TRAIN_XML = "/content/drive/MyDrive/SemEval-2016ABSA Restaurants-Spanish_Train_Subtask1.xml"
TEST_XML = "/content/drive/MyDrive/SP_REST_SB1_TEST.xml.gold"
OUT_DIR = "data/processed"

def parsear_xml_por_oracion(xml_path: str) -> list[dict]:
    """Lee el XML de SemEval-2016 y agrupa las tripletas a nivel de oración."""
    assert os.path.exists(xml_path), f"No se encontró el archivo: {xml_path}"
    tree = ET.parse(xml_path)
    root = tree.getroot()
    oraciones = []

    for review in root.findall(".//Review"):
        review_id = review.attrib.get("rid", "")
        for sentence in review.findall(".//sentence"):
            if sentence.attrib.get("OutOfScope", "FALSE") == "TRUE":
                continue

            sent_id = sentence.attrib.get("id", "")
            text_elem = sentence.find("text")
            texto = text_elem.text.strip() if text_elem is not None and text_elem.text else ""
            if not texto:
                continue

            opiniones = []
            opinions_node = sentence.find("Opinions")
            if opinions_node is not None:
                for op in opinions_node.findall("Opinion"):
                    opiniones.append({
                        "target": op.attrib.get("target", "NULL"),
                        "category": op.attrib.get("category", ""),
                        "polarity": op.attrib.get("polarity", ""),
                        "from": int(op.attrib.get("from", 0)),
                        "to": int(op.attrib.get("to", 0)),
                    })

            oraciones.append({
                "review_id": review_id,
                "sentence_id": sent_id,
                "texto": texto,
                "opiniones": opiniones
            })
    return oraciones

def resumir_particion(nombre: str, datos: list[dict]):
    total_ops = sum(len(x["opiniones"]) for x in datos)
    null_ops = sum(1 for x in datos for op in x["opiniones"] if op["target"] == "NULL")
    con_op = sum(1 for x in datos if len(x["opiniones"]) > 0)
    print(f"\n--- {nombre} ---")
    print(f"  Oraciones totales: {len(datos)} | Con opinión: {con_op} | Sin opinión: {len(datos) - con_op}")
    print(f"  Tripletas totales: {total_ops} | Implícitas (NULL): {null_ops} ({null_ops/max(total_ops,1)*100:.1f}%)")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    datos_train_raw = parsear_xml_por_oracion(TRAIN_XML)
    datos_test = parsear_xml_por_oracion(TEST_XML)

    # Deduplicación verificada por texto normalizado en entrenamiento
    vistos = set()
    datos_train_limpios = []
    duplicados = 0
    for item in datos_train_raw:
        clave = " ".join(item["texto"].lower().split())
        if clave not in vistos:
            vistos.add(clave)
            datos_train_limpios.append(item)
        else:
            duplicados += 1

    print(f"Oraciones en Train original: {len(datos_train_raw)} (duplicados eliminados: {duplicados})")
    print(f"Oraciones en Test oficial:   {len(datos_test)}")

    # Estratificación por categoría + polaridad principal
    etiquetas_estrato = [
        f"{x['opiniones'][0]['category']}__{x['opiniones'][0]['polarity']}"
        if x["opiniones"] else "SIN_OPINION"
        for x in datos_train_limpios
    ]
    conteo = Counter(etiquetas_estrato)
    etiquetas_seguras = [e if conteo[e] >= 2 else "RARE" for e in etiquetas_estrato]

    # Partición estratificada 80% train / 20% val con semilla fija (seed=42)
    train_split, val_split = train_test_split(
        datos_train_limpios,
        test_size=0.20,
        random_state=42,
        stratify=etiquetas_seguras
    )

    # Verificar cero fuga de texto entre train, val y test
    textos_train = {" ".join(x["texto"].lower().split()) for x in train_split}
    textos_val = {" ".join(x["texto"].lower().split()) for x in val_split}
    textos_test = {" ".join(x["texto"].lower().split()) for x in datos_test}

    assert len(textos_train & textos_val) == 0, "¡Fuga detectada entre train y val!"
    print(f"Solapamiento train-val: {len(textos_train & textos_val)} oraciones")
    print(f"Solapamiento (train+val)-test: {len((textos_train | textos_val) & textos_test)} oraciones")

    # Inventarios cerrados (Categorías y Polaridades)
    categorias = sorted({op["category"] for item in train_split for op in item["opiniones"]})
    polaridades = sorted({op["polarity"] for item in train_split for op in item["opiniones"]})

    resumir_particion("TRAIN (80%)", train_split)
    resumir_particion("VAL (20%)", val_split)
    resumir_particion("TEST GOLD (Reservado)", datos_test)

    print(f"\nCategorías cerradas ({len(categorias)}): {categorias}")
    print(f"Polaridades cerradas ({len(polaridades)}): {polaridades}")

    archivos = {
        "train_split.json": train_split,
        "val_split.json": val_split,
        "test_gold.json": datos_test,
        "catalogos.json": {"categories": categorias, "polarities": polaridades}
    }
    for nombre_arch, contenido in archivos.items():
        with open(os.path.join(OUT_DIR, nombre_arch), "w", encoding="utf-8") as f:
            json.dump(contenido, f, ensure_ascii=False, indent=2)

    print(f"\n¡Listo! Los 4 archivos congelados se guardaron en {OUT_DIR}/")

if __name__ == "__main__":
    main()
