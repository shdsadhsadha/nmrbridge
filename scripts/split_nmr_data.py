"""
第2步：数据划分

功能：将原始数据解析、验证、去重、划分为 train/val/test

运行方式：
    python scripts/split_nmr_data.py

输出文件：
    data/processed/train.jsonl
    data/processed/val.jsonl
    data/processed/test.jsonl
    data/processed/data_stats.json
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from src.data_split import split_data


def main():
    print("=" * 60)
    print("第2步：数据划分")
    print("=" * 60)
    
    stats = split_data(
        raw_path=Config.RAW_DATA_PATH,
        output_dir=Config.PROCESSED_DIR,
        train_ratio=Config.TRAIN_RATIO,
        val_ratio=Config.VAL_RATIO,
        test_ratio=Config.TEST_RATIO,
        seed=Config.RANDOM_SEED
    )
    
    print()
    print("数据划分完成！请运行第3步：")
    print("  python scripts/train_contrastive_alignment.py")


if __name__ == '__main__':
    main()