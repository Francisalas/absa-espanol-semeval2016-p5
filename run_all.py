import os
import json
import pandas as pd

def main():
    assert os.path.exists("results/resultados_test_final.json"), "Ejecuta primero la evaluación en test_gold.json."
    with open("results/resultados_test_final.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    df = pd.read_csv("results/tabla_final_test.csv")
    print("=== TABLA FINAL REPRODUCIBLE (SEMEVAL-2016 T5 ESPAÑOL - TEST) ===")
    print(df.to_string(index=False))

    with open("results/bootstrap_test.json", "r", encoding="utf-8") as f:
        boot = json.load(f)
    print("\n=== PRUEBA ESTADÍSTICA PAIRED BOOTSTRAP ===")
    for k, v in boot.items():
        print(f"{k}: diff_F1={v['diff_F1']:+.4f}, p={v['p_value']}")

if __name__ == "__main__":
    main()
