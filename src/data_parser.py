"""
数据解析模块
功能：将NMRMind的原始JSON格式解析为数值格式
"""


def parse_shift(s: str) -> float:
    """
    解析化学位移字符串，增强容错
    'C_16.5' -> 16.5
    'H_1.77' -> 1.77
    """
    try:
        parts = s.split('_')
        return float(parts[1])
    except (IndexError, ValueError):
        raise ValueError(f"无法解析化学位移: '{s}'")


def parse_integration(s: str) -> int:
    """
    解析积分值字符串，增强容错
    '4H' -> 4
    '1H' -> 1
    """
    try:
        return int(s.replace('H', '').strip())
    except ValueError:
        raise ValueError(f"无法解析积分值: '{s}'")


def parse_sample(raw: dict) -> dict:
    """
    将一条原始JSON数据解析为数值格式
    
    Args:
        raw: 原始JSON字典
    
    Returns:
        解析后的字典
    """
    # ¹³C NMR
    c13_shifts = []
    for s in raw.get('13C_NMR', []):
        c13_shifts.append(parse_shift(s))
    
    # ¹H NMR
    h1_shifts = []
    h1_integrals = []
    for p in raw.get('1H_NMR', []):
        if len(p) >= 2:
            h1_shifts.append(parse_shift(p[0]))
            h1_integrals.append(parse_integration(p[1]))
    
    # HSQC（原始数据中标记为"COSY"）
    hsqc = []
    for p in raw.get('COSY', []):
        if len(p) >= 2:
            hsqc.append((parse_shift(p[0]), parse_shift(p[1])))
    
    # ¹H-¹H COSY（原始数据中标记为"HH"）
    hh_cosy = []
    for p in raw.get('HH', []):
        if len(p) >= 2:
            hh_cosy.append((parse_shift(p[0]), parse_shift(p[1])))
    
    # HMBC
    hmbc = []
    for p in raw.get('HMBC', []):
        if len(p) >= 2:
            hmbc.append((parse_shift(p[0]), parse_shift(p[1])))
    
    return {
        'c13_shifts': c13_shifts,
        'h1_shifts': h1_shifts,
        'h1_integrals': h1_integrals,
        'hsqc': hsqc,
        'hh_cosy': hh_cosy,
        'hmbc': hmbc,
        'smiles': raw.get('smiles', ''),
        'formula': raw.get('molecular_formula', '')
    }


def validate_sample(parsed: dict) -> bool:
    """
    验证解析后的样本是否有效
    """
    # 必须有SMILES
    if not parsed['smiles'] or not parsed['smiles'].strip():
        return False
    
    # 至少有一种NMR数据
    has_c13 = len(parsed['c13_shifts']) > 0
    has_h1 = len(parsed['h1_shifts']) > 0
    if not (has_c13 or has_h1):
        return False
    
    # ¹H积分数和位移数必须匹配
    if len(parsed['h1_shifts']) != len(parsed['h1_integrals']):
        return False
    
    # 化学位移范围检查
    for s in parsed['c13_shifts']:
        if s < -10 or s > 250:
            return False
    for s in parsed['h1_shifts']:
        if s < -2 or s > 16:
            return False
    
    return True