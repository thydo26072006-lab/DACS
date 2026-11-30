"""Tiền xử lý EP16dat4 và chia bệnh nhân; không điền hoặc xóa ô thiếu."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
TARGETS = ['ascites', 'copper', 'hepato', 'bili', 'albumin']


def preprocess(source=None, output=None):
    source = Path(source) if source else find_input()
    output = Path(output) if output else ROOT.parent / 'preprocessed_data'
    output.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(source).sort_values(['id', 'day']).reset_index(drop=True)
    expected = ['id', 'day', 'bili', 'albumin', 'hepato', 'ascites', 'copper', 'age', 'sex', 'trt']
    if set(d.columns) != set(expected):
        raise ValueError(f'Sai cấu trúc cột: {list(d.columns)}')
    if d[['id', 'day', 'age', 'sex', 'trt']].isna().any().any():
        raise ValueError('Thiếu khóa hoặc biến phụ trợ của protocol hiện tại')
    if d.duplicated(['id', 'day']).any():
        raise ValueError('Trùng id–day: cần kiểm tra nguồn trước khi xử lý')
    numeric = d.select_dtypes(include='number')
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError('Có giá trị vô cực')
    if not set(d.sex.unique()) <= {'f', 'm'}:
        raise ValueError('sex phải dùng f/m theo dữ liệu báo cáo')
    if d.groupby('id')[['age', 'sex', 'trt', 'ascites', 'copper']].nunique().gt(1).any().any():
        raise ValueError('Biến tĩnh không nhất quán trong cùng bệnh nhân')
    for col in ['ascites', 'hepato']:
        if not set(d[col].dropna().unique()) <= {0, 1}:
            raise ValueError(f'{col} không thuộc miền nhị phân 0/1')
    if d[['day', 'copper', 'bili', 'albumin']].lt(0).any().any():
        raise ValueError('Giá trị âm cần đối chiếu dữ liệu gốc')
    d['sex_num'] = d.sex.map({'f': 0., 'm': 1.})
    train_ids, rest = train_test_split(d.id.unique(), test_size=.3, random_state=2026)
    val_ids, test_ids = train_test_split(rest, test_size=.5, random_state=2026)
    parts = {name: d[d.id.isin(ids)].reset_index(drop=True).copy()
             for name, ids in zip(['train', 'validation', 'test'], [train_ids, val_ids, test_ids])}
    split = pd.DataFrame([{'patient_id': int(i), 'split': name}
                          for name, ids in zip(parts, [train_ids, val_ids, test_ids]) for i in ids])
    split.to_csv(output / 'patient_split.csv', index=False)
    d.to_csv(output / 'EP16dat4_clean.csv', index=False)
    for name, part in parts.items():
        part.to_csv(output / f'{name}.csv', index=False)
    profile = pd.DataFrame({'variable': list(d), 'missing_cells': d.isna().sum().values,
                            'missing_pct': d.isna().mean().values * 100})
    profile.to_csv(output / 'missingness.csv', index=False)
    summary = {'rows': len(d), 'patients': int(d.id.nunique()),
               'original_missing_cells': int(d.isna().sum().sum()),
               'split_patients': {name: int(p.id.nunique()) for name, p in parts.items()},
               'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return d, parts, profile, summary




def find_input():
    """Tìm CSV cạnh ba file code hoặc trong thư mục dữ liệu nguồn hiện tại."""
    candidates = [ROOT / 'EP16dat4.csv', ROOT / 'archived_benchmark/input/EP16dat4.csv']
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError('Truyền --input tới EP16dat4.csv; xem notebook hướng dẫn.')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(json.dumps(preprocess(args.input, args.output)[3], ensure_ascii=False, indent=2))
