"""
数据划分模块
功能：将解析后的数据划分为训练集、验证集、测试集
"""

import json
import os
import random
from tqdm import tqdm
from .data_parser import parse_sample, validate_sample


def split_data(raw_path: str, output_dir: str,
               train_ratio: float = 0.95,
               val_ratio: float = 0.025,
               test_ratio: float = 0.025,
               seed: int = 42):
    """
    读取原始数据 → 解析 → 验证 → 划分 → 保存
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"读取原始数据: {raw_path}")
    
    # 0. 先统计总行数（用于进度条）
    total_lines = 0
    with open(raw_path, 'r', encoding='utf-8') as f:
        for _ in f:
            total_lines += 1
    print(f"总行数: {total_lines:,}")
    
    # 1. 读取并解析所有数据
    valid_samples = []
    invalid_count = 0
    error_details = {}  # 记录各类错误
    
    with open(raw_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, total=total_lines, desc="解析数据"):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                
                # 检查必要字段是否存在
                if 'smiles' not in raw:
                    error_details['missing_smiles'] = error_details.get('missing_smiles', 0) + 1
                    invalid_count += 1
                    continue
                
                parsed = parse_sample(raw)
                if validate_sample(parsed):
                    valid_samples.append(raw)
                else:
                    error_details['validation_failed'] = error_details.get('validation_failed', 0) + 1
                    invalid_count += 1
            except json.JSONDecodeError as e:
                error_details['json_error'] = error_details.get('json_error', 0) + 1
                invalid_count += 1
            except Exception as e:
                error_type = type(e).__name__
                error_details[error_type] = error_details.get(error_type, 0) + 1
                invalid_count += 1
    
    print(f"\n有效样本: {len(valid_samples):,}, 无效样本: {invalid_count:,}")
    if error_details:
        print("无效样本详情:")
        for err_type, count in sorted(error_details.items(), key=lambda x: -x[1]):
            print(f"  {err_type}: {count:,}")
    
    # 2. 按SMILES去重（保留第一次出现的）
    seen_smiles = set()
    unique_samples = []
    dup_count = 0
    for s in valid_samples:
        smiles = s['smiles'].strip()
        if smiles not in seen_smiles:
            seen_smiles.add(smiles)
            unique_samples.append(s)
        else:
            dup_count += 1
    
    print(f"去重: 移除 {dup_count:,} 个重复, 保留 {len(unique_samples):,} 个唯一分子")
    
    # 3. 随机打乱并划分
    random.seed(seed)
    random.shuffle(unique_samples)
    
    n = len(unique_samples)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    # test 取剩余部分
    
    train_data = unique_samples[:n_train]
    val_data = unique_samples[n_train:n_train + n_val]
    test_data = unique_samples[n_train + n_val:]
    
    # 4. 保存
    for split_name, split_data_list in [
        ("train", train_data), ("val", val_data), ("test", test_data)
    ]:
        path = os.path.join(output_dir, f"{split_name}.jsonl")
        with open(path, 'w', encoding='utf-8') as f:
            for sample in split_data_list:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        print(f"  {split_name}: {len(split_data_list):,} 样本 → {path}")
    
    # 5. 保存统计信息
    stats = {
        'total_raw': total_lines,
        'valid': len(valid_samples),
        'invalid': invalid_count,
        'error_details': error_details,
        'duplicates_removed': dup_count,
        'unique': len(unique_samples),
        'train': len(train_data),
        'val': len(val_data),
        'test': len(test_data),
        'ratios': {
            'train': round(len(train_data) / n, 4) if n > 0 else 0,
            'val': round(len(val_data) / n, 4) if n > 0 else 0,
            'test': round(len(test_data) / n, 4) if n > 0 else 0,
        }
    }
    stats_path = os.path.join(output_dir, "data_stats.json")
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"  统计信息 → {stats_path}")
    
    return stats