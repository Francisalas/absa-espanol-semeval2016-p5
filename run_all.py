import os, json, pandas as pd
def main():
    df = pd.read_csv("results/tabla_final_test.csv")
    print("=== TABLA FINAL ===")
    print(df.to_string(index=False))
    if os.path.exists("results/bootstrap_test.json"):
        boot = json.load(open("results/bootstrap_test.json", "r", encoding="utf-8"))
        print("\n=== BOOTSTRAP ===")
        for k, v in boot.items():
            print(f"{k}: diff={v['diff_F1']:+.4f}, p={v['p_value']}")
if __name__ == "__main__":
    main()
