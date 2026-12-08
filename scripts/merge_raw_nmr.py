"""
第0步：合并原始数据文件

功能：将 data/raw/ 目录下的多个json/jsonl文件合并为一个 jsonl 文件

运行方式：
    python scripts/merge_raw_nmr.py
"""

import sys
import os
import json
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


def merge_raw_files(raw_dir: str, output_path: str):
    """
    将 raw_dir 下所有 json/jsonl 文件合并为一个 jsonl 文件
    
    支持的文件格式：
    - jsonl：每行一个JSON对象
    - json：可能是JSON数组 [{...}, {...}] 或每行一个JSON对象
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 收集所有json/jsonl文件
    raw_files = sorted([
        os.path.join(raw_dir, f)
        for f in os.listdir(raw_dir)
        if f.endswith('.json') or f.endswith('.jsonl')
    ])
    
    if not raw_files:
        print(f"错误：{raw_dir} 下没有找到 .json 或 .jsonl 文件！")
        return 0
    
    print(f"找到 {len(raw_files)} 个原始数据文件：")
    for f in raw_files:
        print(f"  - {os.path.basename(f)}")
    print()
    
    total_count = 0
    error_count = 0
    
    with open(output_path, 'w', encoding='utf-8') as out_f:
        for file_path in raw_files:
            file_count = 0
            file_name = os.path.basename(file_path)
            
            with open(file_path, 'r', encoding='utf-8') as in_f:
                content = in_f.read().strip()
            
            # 尝试判断文件格式
            if content.startswith('['):
                # -------- 格式1: JSON数组 [{"smiles":...}, {"smiles":...}] --------
                try:
                    data_list = json.loads(content)
                    for item in data_list:
                        if isinstance(item, dict) and 'smiles' in item:
                            out_f.write(json.dumps(item, ensure_ascii=False) + '\n')
                            file_count += 1
                        else:
                            error_count += 1
                except json.JSONDecodeError:
                    print(f"  警告：{file_name} 作为JSON数组解析失败，尝试逐行解析...")
                    # 回退到逐行解析
                    for line in content.split('\n'):
                        line = line.strip().rstrip(',')  # 去掉可能的逗号
                        if not line or line in ('[', ']'):
                            continue
                        try:
                            item = json.loads(line)
                            if isinstance(item, dict) and 'smiles' in item:
                                out_f.write(json.dumps(item, ensure_ascii=False) + '\n')
                                file_count += 1
                        except json.JSONDecodeError:
                            error_count += 1
            else:
                # -------- 格式2: JSONL，每行一个JSON对象 --------
                for line in content.split('\n'):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                        if isinstance(item, dict) and 'smiles' in item:
                            out_f.write(json.dumps(item, ensure_ascii=False) + '\n')
                            file_count += 1
                        else:
                            error_count += 1
                    except json.JSONDecodeError:
                        error_count += 1
            
            total_count += file_count
            print(f"  {file_name}: {file_count:,} 条有效记录")
    
    print()
    print(f"合并完成！")
    print(f"  总有效记录: {total_count:,}")
    print(f"  解析失败: {error_count:,}")
    print(f"  输出文件: {os.path.abspath(output_path)}")
    
    return total_count


def main():
    print("=" * 60)
    print("第0步：合并原始数据文件")
    print("=" * 60)
    
    raw_dir = Config.RAW_DIR  # data/raw/
    output_path = Config.RAW_DATA_PATH  # data/raw/nmrmind_data.jsonl
    
    total = merge_raw_files(raw_dir, output_path)
    
    if total > 0:
        print()
        print("请运行下一步：")
        print("  python scripts/inspect_nmr_data.py")


if __name__ == '__main__':
    main()