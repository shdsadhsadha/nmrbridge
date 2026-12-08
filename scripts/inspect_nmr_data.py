"""
第1步：检查数据

运行方式：
    python scripts/inspect_nmr_data.py
"""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


def main():
    raw_dir = Config.RAW_DIR
    merged_path = Config.RAW_DATA_PATH
    
    # 检查原始目录
    if not os.path.exists(raw_dir):
        print(f"错误：原始数据目录不存在: {os.path.abspath(raw_dir)}")
        print(f"请创建目录并放入json文件")
        return
    
    # 列出原始文件
    raw_files = [f for f in os.listdir(raw_dir) 
                 if f.endswith('.json') or f.endswith('.jsonl')]
    
    if not raw_files:
        print(f"错误：{os.path.abspath(raw_dir)} 下没有json/jsonl文件！")
        return
    
    print(f"原始数据目录: {os.path.abspath(raw_dir)}")
    print(f"发现 {len(raw_files)} 个数据文件:")
    for f in sorted(raw_files):
        fpath = os.path.join(raw_dir, f)
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        print(f"  - {f}  ({size_mb:.1f} MB)")
    
    # 检查合并文件
    if os.path.exists(merged_path):
        with open(merged_path, 'r', encoding='utf-8') as f:
            num_lines = sum(1 for _ in f)
        print(f"\n已合并文件: {os.path.basename(merged_path)} ({num_lines:,} 行)")
        
        # 预览前3条
        print("\n前3条数据预览:")
        with open(merged_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= 3:
                    break
                data = json.loads(line.strip())
                print(f"  [{i+1}] SMILES: {data['smiles'][:60]}...")
                print(f"       ¹³C peaks: {len(data.get('13C_NMR', []))}, "
                      f"¹H peaks: {len(data.get('1H_NMR', []))}, "
                      f"HSQC: {len(data.get('COSY', []))}, "
                      f"COSY: {len(data.get('HH', []))}, "
                      f"HMBC: {len(data.get('HMBC', []))}")
        
        print("\n数据已就绪！请运行：")
        print("  python scripts/split_nmr_data.py")
    else:
        print(f"\n合并文件尚未创建，请先运行：")
        print("  python scripts/merge_raw_nmr.py")


if __name__ == '__main__':
    main()