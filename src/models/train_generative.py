import argparse
import json
import os
import random
import re
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from src.evaluation.metrics import evaluar_predicciones

def fijar_semilla(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def construir_system_prompt(catalogos: dict, usar_few_shot: bool = False) -> str:
    cats = ", ".join(catalogos["categories"])
    pols = ", ".join(catalogos["polarities"])
    base = (
        "Eres un sistema experto de análisis de sentimiento por aspectos (ABSA) en reseñas de restaurantes en español.\n"
        "Extrae todas las tripletas de opinión como una lista JSON válida con el formato:\n"
        '[{"target": "<fragmento literal de la reseña o NULL si es implícito>", '
        '"category": "<categoría>", "polarity": "<polaridad>"}]\n'
        f"Categorías permitidas: [{cats}].\n"
        f"Polaridades permitidas: [{pols}].\n"
        "Reglas estrictas:\n"
        "1. Si el aspecto se menciona explícitamente, copia el fragmento exacto tal como aparece en la reseña.\n"
        '2. Si la opinión es implícita y no nombra un objeto concreto, usa "NULL" en target.\n'
        "3. Si la oración no expresa ninguna opinión, responde exactamente: []\n"
        "4. Responde ÚNICAMENTE con el arreglo JSON, sin texto adicional ni bloques markdown."
    )
    if usar_few_shot:
        ejemplos = (
            "\n\nEjemplos:\n"
            'Reseña: "La paella estaba espectacular pero el camarero fue muy lento."\n'
            'Salida: [{"target": "paella", "category": "FOOD#QUALITY", "polarity": "positive"}, '
            '{"target": "camarero", "category": "SERVICE#GENERAL", "polarity": "negative"}]\n'
            'Reseña: "Muy caro para lo que ofrecen."\n'
            'Salida: [{"target": "NULL", "category": "FOOD#PRICES", "polarity": "negative"}]\n'
            'Reseña: "Fuimos a cenar el sábado por la noche."\n'
            "Salida: []"
        )
        return base + ejemplos
    return base

def parsear_salida_json(texto_generado: str) -> list[dict]:
    """Extrae y valida la lista JSON generada; si es inválida, registra una entrada penalizable en H_rate."""
    limpio = texto_generado.strip()
    match = re.search(r"\[.*\]", limpio, flags=re.DOTALL)
    if not match:
        if limpio == "":
            return []
        return [{"target": "__JSON_INVALIDO__", "category": "INVALID", "polarity": "invalid"}]

    try:
        data = json.loads(match.group(0))
        if not isinstance(data, list):
            return [{"target": "__JSON_INVALIDO__", "category": "INVALID", "polarity": "invalid"}]

        opiniones = []
        for elem in data:
            if not isinstance(elem, dict):
                opiniones.append({"target": "__JSON_INVALIDO__", "category": "INVALID", "polarity": "invalid"})
                continue
            opiniones.append({
                "target": str(elem.get("target", "NULL")).strip(),
                "category": str(elem.get("category", "INVALID")).strip().upper(),
                "polarity": str(elem.get("polarity", "invalid")).strip().lower(),
            })
        return opiniones
    except Exception:
        return [{"target": "__JSON_INVALIDO__", "category": "INVALID", "polarity": "invalid"}]

class ABSAGenerativeDataset(Dataset):
    def __init__(self, data: list[dict], tokenizer, system_prompt: str, max_len: int = 384):
        self.samples = []
        for item in data:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f'Reseña: "{item["texto"]}"'},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            ops_limpias = [
                {
                    "target": op["target"],
                    "category": op["category"],
                    "polarity": op["polarity"],
                }
                for op in item.get("opiniones", [])
            ]
            target_text = json.dumps(ops_limpias, ensure_ascii=False) + tokenizer.eos_token

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]

            input_ids = (prompt_ids + target_ids)[:max_len]
            labels = ([-100] * len(prompt_ids) + target_ids)[:max_len]

            self.samples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_sft(batch, pad_id: int):
    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, x in enumerate(batch):
        l = len(x["input_ids"])
        input_ids[i, :l] = x["input_ids"]
        attention_mask[i, :l] = 1
        labels[i, :l] = x["labels"]

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

@torch.no_grad()
def generar_predicciones(model, tokenizer, dataset_eval: list[dict], system_prompt: str, batch_size: int = 16) -> list[dict]:
    model.eval()
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    prompts = []
    for item in dataset_eval:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f'Reseña: "{item["texto"]}"'},
        ]
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    predicciones = []
    for ini in range(0, len(prompts), batch_size):
        batch_prompts = prompts[ini:ini + batch_size]
        batch_items = dataset_eval[ini:ini + batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        outputs = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_tokens = outputs[:, prompt_len:]
        textos_gen = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

        for item, raw_out in zip(batch_items, textos_gen):
            ops = parsear_salida_json(raw_out)
            predicciones.append({
                "sentence_id": item["sentence_id"],
                "texto": item["texto"],
                "opiniones": ops,
                "raw_output": raw_out.strip(),
            })

    tokenizer.padding_side = prev_side
    return predicciones

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--mode", type=str, choices=["few_shot", "lora"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    fijar_semilla(args.seed)
    print(f"Iniciando modelo generativo ({args.model_name}) | modo={args.mode} | seed={args.seed}")

    with open("data/processed/train_split.json", "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open("data/processed/val_split.json", "r", encoding="utf-8") as f:
        val_data = json.load(f)
    with open("data/processed/catalogos.json", "r", encoding="utf-8") as f:
        catalogos = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )

    os.makedirs("results", exist_ok=True)

    if args.mode == "few_shot":
        sys_prompt = construir_system_prompt(catalogos, usar_few_shot=True)
        val_preds = generar_predicciones(model, tokenizer, val_data, sys_prompt, batch_size=16)
        metricas = evaluar_predicciones(val_data, val_preds, catalogos)

        print(f"\n=== RESULTADO VAL GENERATIVO FEW-SHOT (seed={args.seed}) ===")
        for k, v in metricas.items():
            print(f"  {k}: {v}")

        out_path = f"results/val_gen_fewshot_seed{args.seed}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {"model": args.model_name, "mode": "few_shot", "seed": args.seed, "metricas": metricas, "predicciones": val_preds},
                f, ensure_ascii=False, indent=2
            )
        print(f"Guardado en {out_path}")
        return

    # Modo LoRA (ajuste fino ligero)
    sys_prompt = construir_system_prompt(catalogos, usar_few_shot=False)
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = ABSAGenerativeDataset(train_data, tokenizer, sys_prompt, max_len=384)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_sft(b, tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=max(total_steps, 1)
    )

    mejor_f1 = -1.0
    mejores_metricas = None
    mejores_preds = None
    ckpt_dir = f"checkpoints/gen_lora_seed{args.seed}"
    os.makedirs(ckpt_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            outputs = model(
                input_ids=batch["input_ids"].to(model.device),
                attention_mask=batch["attention_mask"].to(model.device),
                labels=batch["labels"].to(model.device),
            )
            loss = outputs.loss / args.grad_accum
            loss.backward()
            total_loss += outputs.loss.item()

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val_preds = generar_predicciones(model, tokenizer, val_data, sys_prompt, batch_size=16)
        metricas = evaluar_predicciones(val_data, val_preds, catalogos)
        print(
            f"Época {epoch}/{args.epochs} | Loss: {total_loss/len(train_loader):.4f} | "
            f"Val F1: {metricas['f1_tripletas']:.4f} (Exp: {metricas['f1_explicitos']:.4f}, "
            f"Null: {metricas['f1_implicitos_null']:.4f}, H_rate: {metricas['h_rate']:.4f})"
        )

        if metricas["f1_tripletas"] > mejor_f1:
            mejor_f1 = metricas["f1_tripletas"]
            mejores_metricas = metricas
            mejores_preds = val_preds
            model.save_pretrained(ckpt_dir)

    print(f"\n=== MEJOR RESULTADO VAL GENERATIVO LORA (seed={args.seed}) ===")
    for k, v in mejores_metricas.items():
        print(f"  {k}: {v}")

    out_path = f"results/val_gen_lora_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"model": args.model_name, "mode": "lora", "seed": args.seed, "metricas": mejores_metricas, "predicciones": mejores_preds},
            f, ensure_ascii=False, indent=2
        )
    print(f"Resultados guardados en {out_path}")

if __name__ == "__main__":
    main()
