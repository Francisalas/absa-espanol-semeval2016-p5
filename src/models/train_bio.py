import argparse
import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from src.evaluation.metrics import evaluar_predicciones

BIO_LABELS = [
    "O",
    "B-POS", "I-POS",
    "B-NEG", "I-NEG",
    "B-NEU", "I-NEU",
    "B-CON", "I-CON",
]
LABEL2ID = {l: i for i, l in enumerate(BIO_LABELS)}
ID2LABEL = {i: l for i, l in enumerate(BIO_LABELS)}

POL_TO_SHORT = {
    "positive": "POS",
    "negative": "NEG",
    "neutral": "NEU",
    "conflict": "CON",
}
SHORT_TO_POL = {v: k for k, v in POL_TO_SHORT.items()}

def fijar_semilla(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class ABSABioDataset(Dataset):
    def __init__(self, data: list[dict], tokenizer, cat2id: dict, max_len: int = 128):
        self.samples = []
        for item in data:
            texto = item["texto"]
            enc = tokenizer(
                texto,
                truncation=True,
                max_length=max_len,
                return_offsets_mapping=True,
                return_tensors="pt"
            )
            input_ids = enc["input_ids"].squeeze(0)
            attention_mask = enc["attention_mask"].squeeze(0)
            offsets = enc["offset_mapping"].squeeze(0).tolist()

            bio_tags = [LABEL2ID["O"]] * len(offsets)
            spans_gold = []  # lista de tuplas (tok_ini, tok_fin, cat_id)

            for i, (s, e) in enumerate(offsets):
                if s == 0 and e == 0:
                    bio_tags[i] = -100  # Ignorar tokens especiales ([CLS], [SEP], <s>, </s>)

            for op in item.get("opiniones", []):
                target = str(op.get("target", "NULL")).strip()
                if target.upper() == "NULL":
                    continue
                op_from = int(op.get("from", 0))
                op_to = int(op.get("to", 0))
                pol_short = POL_TO_SHORT.get(op.get("polarity", "").lower())
                cat_id = cat2id.get(op.get("category", "").upper())
                if pol_short is None or cat_id is None or op_to <= op_from:
                    continue

                tok_indices = [
                    idx for idx, (s, e) in enumerate(offsets)
                    if e > s and s < op_to and e > op_from
                ]
                if not tok_indices:
                    continue

                # Evitar sobrescribir un span ya etiquetado si hay solapamiento
                if any(bio_tags[idx] != LABEL2ID["O"] for idx in tok_indices):
                    spans_gold.append((tok_indices[0], tok_indices[-1], cat_id))
                    continue

                bio_tags[tok_indices[0]] = LABEL2ID[f"B-{pol_short}"]
                for idx in tok_indices[1:]:
                    bio_tags[idx] = LABEL2ID[f"I-{pol_short}"]
                spans_gold.append((tok_indices[0], tok_indices[-1], cat_id))

            self.samples.append({
                "texto": texto,
                "sentence_id": item["sentence_id"],
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "bio_labels": torch.tensor(bio_tags, dtype=torch.long),
                "offsets": offsets,
                "spans_gold": spans_gold,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_bio(batch):
    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    bio_labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, x in enumerate(batch):
        l = len(x["input_ids"])
        input_ids[i, :l] = x["input_ids"]
        attention_mask[i, :l] = x["attention_mask"]
        bio_labels[i, :l] = x["bio_labels"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "bio_labels": bio_labels,
        "spans_gold": [x["spans_gold"] for x in batch],
        "offsets": [x["offsets"] for x in batch],
        "textos": [x["texto"] for x in batch],
        "sentence_ids": [x["sentence_id"] for x in batch],
    }

class BioJointABSA(nn.Module):
    def __init__(self, model_name: str, num_bio: int, num_cats: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.bio_head = nn.Linear(hidden, num_bio)
        self.cat_head = nn.Linear(hidden * 2, num_cats)

    def forward(self, input_ids, attention_mask, bio_labels=None, spans_gold=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = self.dropout(out.last_hidden_state)  # [B, L, H]
        bio_logits = self.bio_head(seq_out)            # [B, L, num_bio]

        loss = None
        if bio_labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss_bio = loss_fct(bio_logits.view(-1, bio_logits.size(-1)), bio_labels.view(-1))

            span_reps = []
            span_targets = []
            for b_idx, spans in enumerate(spans_gold):
                cls_vec = seq_out[b_idx, 0]
                for ini, fin, cat_id in spans:
                    span_mean = seq_out[b_idx, ini:fin + 1].mean(dim=0)
                    span_reps.append(torch.cat([cls_vec, span_mean], dim=-1))
                    span_targets.append(cat_id)

            if span_reps:
                cat_logits = self.cat_head(torch.stack(span_reps))
                cat_targets = torch.tensor(span_targets, dtype=torch.long, device=input_ids.device)
                loss_cat = nn.CrossEntropyLoss()(cat_logits, cat_targets)
                loss = loss_bio + loss_cat
            else:
                loss = loss_bio

        return loss, bio_logits, seq_out

def decodificar_oracion(bio_pred_ids, seq_vec, offsets, texto: str, cat_head, id2cat: dict) -> list[dict]:
    spans = []
    actual_pol = None
    ini_tok = None

    for idx, (s, e) in enumerate(offsets):
        tag_id = bio_pred_ids[idx]
        if e <= s:  # token especial
            if actual_pol is not None:
                spans.append((ini_tok, idx - 1, actual_pol))
                actual_pol = None
            continue

        etiqueta = ID2LABEL[tag_id]
        if etiqueta.startswith("B-"):
            if actual_pol is not None:
                spans.append((ini_tok, idx - 1, actual_pol))
            actual_pol = etiqueta[2:]
            ini_tok = idx
        elif etiqueta.startswith("I-"):
            pol = etiqueta[2:]
            if actual_pol == pol:
                continue
            else:
                if actual_pol is not None:
                    spans.append((ini_tok, idx - 1, actual_pol))
                actual_pol = pol
                ini_tok = idx
        else:
            if actual_pol is not None:
                spans.append((ini_tok, idx - 1, actual_pol))
                actual_pol = None

    if actual_pol is not None:
        spans.append((ini_tok, len(offsets) - 2, actual_pol))

    opiniones = []
    vistos = set()
    cls_vec = seq_vec[0]

    for t_ini, t_fin, pol_short in spans:
        valid_offsets = [offsets[k] for k in range(t_ini, t_fin + 1) if offsets[k][1] > offsets[k][0]]
        if not valid_offsets:
            continue
        c_ini = valid_offsets[0][0]
        c_fin = valid_offsets[-1][1]
        target = texto[c_ini:c_fin].strip()
        if not target:
            continue

        span_mean = seq_vec[t_ini:t_fin + 1].mean(dim=0)
        cat_logits = cat_head(torch.cat([cls_vec, span_mean], dim=-1))
        cat_id = int(torch.argmax(cat_logits).item())
        category = id2cat[cat_id]
        polarity = SHORT_TO_POL[pol_short]

        clave = (target.lower(), category, polarity)
        if clave not in vistos:
            vistos.add(clave)
            opiniones.append({"target": target, "category": category, "polarity": polarity})

    return opiniones

@torch.no_grad()
def predecir(model, loader, device, id2cat: dict) -> list[dict]:
    model.eval()
    predicciones = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        _, bio_logits, seq_out = model(input_ids, attention_mask)
        bio_preds = torch.argmax(bio_logits, dim=-1).cpu().tolist()

        for i in range(len(batch["textos"])):
            ops = decodificar_oracion(
                bio_preds[i],
                seq_out[i],
                batch["offsets"][i],
                batch["textos"][i],
                model.cat_head,
                id2cat
            )
            predicciones.append({
                "sentence_id": batch["sentence_ids"][i],
                "texto": batch["textos"][i],
                "opiniones": ops
            })
    return predicciones

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--alias", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    fijar_semilla(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrenando {args.alias} ({args.model_name}) | seed={args.seed} | device={device}")

    with open("data/processed/train_split.json", "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open("data/processed/val_split.json", "r", encoding="utf-8") as f:
        val_data = json.load(f)
    with open("data/processed/catalogos.json", "r", encoding="utf-8") as f:
        catalogos = json.load(f)

    categorias = catalogos["categories"]
    cat2id = {c: i for i, c in enumerate(categorias)}
    id2cat = {i: c for i, c in enumerate(categorias)}

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    train_ds = ABSABioDataset(train_data, tokenizer, cat2id, max_len=128)
    val_ds = ABSABioDataset(val_data, tokenizer, cat2id, max_len=128)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_bio)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_bio)

    model = BioJointABSA(args.model_name, len(BIO_LABELS), len(categorias)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    mejor_f1 = -1.0
    mejores_metricas = None
    mejores_preds = None
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = f"checkpoints/bio_{args.alias}_seed{args.seed}.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            loss, _, _ = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["bio_labels"].to(device),
                batch["spans_gold"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        val_preds = predecir(model, val_loader, device, id2cat)
        metricas = evaluar_predicciones(val_data, val_preds, catalogos)
        print(
            f"Época {epoch}/{args.epochs} | Loss: {total_loss/len(train_loader):.4f} | "
            f"Val F1: {metricas['f1_tripletas']:.4f} (Exp: {metricas['f1_explicitos']:.4f}, H_rate: {metricas['h_rate']:.4f})"
        )

        if metricas["f1_tripletas"] > mejor_f1:
            mejor_f1 = metricas["f1_tripletas"]
            mejores_metricas = metricas
            mejores_preds = val_preds
            torch.save(model.state_dict(), ckpt_path)

    print(f"\n=== MEJOR RESULTADO VAL ({args.alias} | seed={args.seed}) ===")
    for k, v in mejores_metricas.items():
        print(f"  {k}: {v}")

    os.makedirs("results", exist_ok=True)
    out_path = f"results/val_bio_{args.alias}_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"model": args.model_name, "seed": args.seed, "metricas": mejores_metricas, "predicciones": mejores_preds},
            f, ensure_ascii=False, indent=2
        )
    print(f"Resultados guardados en {out_path}")

if __name__ == "__main__":
    main()
