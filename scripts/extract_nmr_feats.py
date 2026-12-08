"""
预提取 NMR 特征
用法:
    python scripts/extract_nmr_feats.py \
        --data_path ./datasets/train.jsonl \
        --encoder_ckpt ./checkpoint/nmr_mae/best_nmr_encoder.pt \
        --output_path ./datasets/nmr_feats_train.pkl
"""
import os, sys, json, pickle, argparse
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.nmr_mae_model import NMRMAEEncoder
from src.nmr_tokenizer import tokenize_sample, collate_tokens


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--encoder_ckpt', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--max_tokens', type=int, default=256)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--device', type=str, default='cuda')
    return parser.parse_args()


def load_nmr_encoder(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ckpt.get('config', {})
    encoder = NMRMAEEncoder(
        d_model=cfg.get('d_model', 256),
        nhead=cfg.get('nhead', 4),
        num_layers=cfg.get('encoder_layers', 8),
        num_rbf=cfg.get('num_rbf', 64),
        max_tokens=cfg.get('max_tokens', 256),
        dropout=cfg.get('dropout', 0.1),
    ).to(device)
    encoder.load_state_dict(ckpt['encoder_state_dict'], strict=True)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    print(f"NMR encoder loaded from {ckpt_path}")
    return encoder


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    encoder = load_nmr_encoder(args.encoder_ckpt, device)

    print(f"Reading {args.data_path} ...")
    smiles_list = []
    tokenized_list = []
    skipped = 0

    with open(args.data_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    if args.max_samples:
        lines = lines[:args.max_samples]

    for line in tqdm(lines, desc="Tokenizing"):
        line = line.strip()
        if not line: continue
        try:
            raw = json.loads(line)
            smi = raw.get('smiles', '').strip()
            if not smi:
                skipped += 1; continue
            tok = tokenize_sample(raw)
            if tok['num_tokens'] < 2:
                skipped += 1; continue
            smiles_list.append(smi)
            tokenized_list.append(tok)
        except Exception:
            skipped += 1

    print(f"Valid: {len(smiles_list)}, Skipped: {skipped}")

    all_feats = []
    bs = args.batch_size
    for i in tqdm(range(0, len(tokenized_list), bs), desc="Extracting"):
        batch_toks = tokenized_list[i:i + bs]
        batch = collate_tokens(batch_toks, max_tokens=args.max_tokens)
        token_attrs = batch['token_attrs'].to(device)
        modality_ids = batch['modality_ids'].to(device)
        token_mask = batch['token_mask'].to(device)
        with torch.no_grad():
            feat = encoder.get_global_feature(token_attrs, modality_ids, token_mask)
            all_feats.append(feat.cpu().numpy())

    all_feats = np.concatenate(all_feats, axis=0)
    print(f"Feature shape: {all_feats.shape}")

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, 'wb') as f:
        pickle.dump({
            'smiles_list': smiles_list,
            'feats': all_feats,
            'resume': args.encoder_ckpt,
        }, f)
    print(f"Saved to {args.output_path}")


if __name__ == '__main__':
    main()