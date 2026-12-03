from collections import Counter

def normalizar_texto(texto: str) -> str:
    return " ".join(texto.lower().strip().split())

def normalizar_tripleta(op: dict) -> tuple[str, str, str]:
    target = op.get("target", "NULL")
    target_norm = "NULL" if str(target).strip().upper() == "NULL" else normalizar_texto(str(target))
    cat_norm = str(op.get("category", "")).strip().upper()
    pol_norm = str(op.get("polarity", "")).strip().lower()
    return (target_norm, cat_norm, pol_norm)

def evaluar_predicciones(
    gold_data: list[dict],
    pred_data: list[dict],
    catalogos: dict
) -> dict:
    """Calcula P, R, F1 exacto de tripletas, F1 explícito/implícito y Tasa de Alucinación."""
    categorias_validas = set(catalogos["categories"])
    polaridades_validas = set(catalogos["polarities"])

    tp = fp = fn = 0
    tp_exp = fp_exp = fn_exp = 0
    tp_imp = fp_imp = fn_imp = 0

    total_predichas = 0
    alucinadas = 0

    for gold_item, pred_item in zip(gold_data, pred_data):
        texto_norm = normalizar_texto(gold_item["texto"])
        gold_trips = Counter(normalizar_tripleta(op) for op in gold_item.get("opiniones", []))
        pred_trips = Counter(normalizar_tripleta(op) for op in pred_item.get("opiniones", []))

        # Conteo global exacto
        coincidencias = gold_trips & pred_trips
        tp += sum(coincidencias.values())
        fp += sum((pred_trips - gold_trips).values())
        fn += sum((gold_trips - pred_trips).values())

        # Desglose explícito (target != NULL) vs implícito (target == NULL)
        g_exp = Counter({k: v for k, v in gold_trips.items() if k[0] != "NULL"})
        p_exp = Counter({k: v for k, v in pred_trips.items() if k[0] != "NULL"})
        tp_exp += sum((g_exp & p_exp).values())
        fp_exp += sum((p_exp - g_exp).values())
        fn_exp += sum((g_exp - p_exp).values())

        g_imp = Counter({k: v for k, v in gold_trips.items() if k[0] == "NULL"})
        p_imp = Counter({k: v for k, v in pred_trips.items() if k[0] == "NULL"})
        tp_imp += sum((g_imp & p_imp).values())
        fp_imp += sum((p_imp - g_imp).values())
        fn_imp += sum((g_imp - p_imp).values())

        # Tasa de Alucinación (H_rate)
        for op in pred_item.get("opiniones", []):
            total_predichas += 1
            t_raw = str(op.get("target", "NULL")).strip()
            c_raw = str(op.get("category", "")).strip().upper()
            p_raw = str(op.get("polarity", "")).strip().lower()

            target_invalido = (t_raw.upper() != "NULL") and (normalizar_texto(t_raw) not in texto_norm)
            cat_invalida = c_raw not in categorias_validas
            pol_invalida = p_raw not in polaridades_validas

            if target_invalido or cat_invalida or pol_invalida:
                alucinadas += 1

    def calc_prf(tp_v, fp_v, fn_v):
        p = tp_v / (tp_v + fp_v) if (tp_v + fp_v) > 0 else 0.0
        r = tp_v / (tp_v + fn_v) if (tp_v + fn_v) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return round(p, 4), round(r, 4), round(f1, 4)

    p, r, f1 = calc_prf(tp, fp, fn)
    _, _, f1_exp = calc_prf(tp_exp, fp_exp, fn_exp)
    _, _, f1_imp = calc_prf(tp_imp, fp_imp, fn_imp)
    h_rate = round(alucinadas / total_predichas, 4) if total_predichas > 0 else 0.0

    return {
        "precision": p,
        "recall": r,
        "f1_tripletas": f1,
        "f1_explicitos": f1_exp,
        "f1_implicitos_null": f1_imp,
        "h_rate": h_rate,
        "total_predichas": total_predichas
    }
