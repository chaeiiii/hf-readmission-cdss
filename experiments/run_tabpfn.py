"""C 담당 TabPFN M2/M4 Validation 실험.

실행 (프로젝트 루트): CUDA_VISIBLE_DEVICES=0 python experiments/run_tabpfn.py
입력: data/processed/hf_baseline_merged.csv, hf_split_index.csv
출력: results/tabpfn_validation_metrics.csv, tabpfn_validation_predictions.csv

중요: 기존 split CSV 필수; 새 split 생성 안 함. Test 학습/평가에 사용 안 함.
TabPFN v9 기본 사전학습 모델, 원본 범주형 + NaN 직접 처리.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed' / 'hf_baseline_merged.csv'
SPLIT = ROOT / 'data' / 'processed' / 'hf_split_index.csv'
OUT = ROOT / 'results'
TARGET = 'readmission_30d_unplanned'
SEED = 42

M0_NUMERIC = ['age', 'los_days', 'prior_admission_count',
              'prior_admission_count_365d', 'has_prior_admission']
COMORBIDITY = ['has_af_prior', 'has_ihd_prior', 'has_htn_prior',
               'has_vhd_prior', 'has_ckd_prior', 'has_dm_prior', 'has_copd_prior']
MEDICATION = ['rx_loop_diuretic_pre24h_enteral', 'rx_beta_blocker_pre24h_enteral',
              'rx_acei_pre24h_enteral', 'rx_arb_pre24h_enteral',
              'rx_mra_pre24h_enteral']
LAB_NAMES = ['creatinine', 'bun', 'sodium', 'potassium', 'hemoglobin',
             'wbc', 'platelet', 'bicarbonate', 'glucose']
LAB_LAST = [f'{x}_last' for x in LAB_NAMES]
LAB_FIRST_LAST = [f'{x}_{t}' for x in LAB_NAMES for t in ('first', 'last')]
MISSING = [f'{c}_missing' for c in LAB_FIRST_LAST]
CATEGORICAL = ['gender'] + MEDICATION


M4_PREDICTIONS_FILENAME = 'm4_all_tabpfn_predictions.csv'


def m4_predictions_path(directory: Path) -> Path:
    """Prefer the standalone M4 run; older checkouts have a combined CSV."""
    current = directory / M4_PREDICTIONS_FILENAME
    historical = directory / 'tabpfn_multimodal_predictions.csv'
    if current.is_file() or not historical.is_file():
        return current
    return historical


def load_split(data: pd.DataFrame, split: pd.DataFrame):
    """Saved split is authoritative: supports admission-level or patient-level files."""
    if 'split' not in split.columns:
        raise ValueError(f"분할 CSV에 'split' 컬럼이 필요합니다. 현재 컬럼: {split.columns.tolist()}")
    norm = {'train': 'train', 'training': 'train', 'val': 'validation',
            'valid': 'validation', 'validation': 'validation',
            'test': 'test', 'testing': 'test'}
    split = split.copy()
    split['split'] = split['split'].astype(str).str.strip().str.lower().map(norm)
    if split['split'].isna().any():
        raise ValueError('분할 CSV에 허용되지 않는 split 값이 있습니다.')

    if 'hadm_id' in split.columns:
        if split['hadm_id'].duplicated().any():
            raise ValueError('분할 CSV에서 hadm_id가 중복되었습니다.')
        keep = ['hadm_id', 'split']
        if 'subject_id' in split.columns:
            keep.append('subject_id')
        joined = data.merge(split[keep], on='hadm_id', how='left',
                            validate='one_to_one', suffixes=('', '_split'))
        if 'subject_id_split' in joined:
            if not joined['subject_id'].equals(joined['subject_id_split']):
                raise ValueError('분할 CSV subject_id가 원본과 불일치합니다.')
            joined = joined.drop(columns='subject_id_split')
    else:
        if 'subject_id' not in split.columns:
            raise ValueError('분할 CSV에는 hadm_id 또는 subject_id가 있어야 합니다.')
        if split['subject_id'].duplicated().any():
            raise ValueError('환자 단위 분할 CSV에서 subject_id 중복이 있습니다.')
        joined = data.merge(split[['subject_id','split']], on='subject_id',
                            how='left', validate='many_to_one')

    if joined['split'].isna().any() or len(joined) != len(data):
        raise ValueError('원본 입원 중 분할 누락 또는 행 개수 불일치가 있습니다.')
    if joined.groupby('subject_id')['split'].nunique().gt(1).any():
        raise ValueError('동일 환자가 여러 split에 존재합니다.')

    expected = {'train': (5705, 1449), 'validation': (1153, 288), 'test': (1219, 310)}
    for name, (n, pos) in expected.items():
        part = joined.loc[joined['split'].eq(name)]
        if len(part) != n or int(part[TARGET].sum()) != pos:
            raise ValueError(f'{name} 분할 불일치: {len(part)}건, 양성 {int(part[TARGET].sum())}건; 예상 {(n,pos)}')
        print(f'{name:10s} {len(part):5d}건 / 재입원 {int(part[TARGET].sum()):4d}건 / 환자 {part.subject_id.nunique():4d}명')
    return joined


def make_features(frame: pd.DataFrame, variant: str):
    df = frame.copy()
    lab_cols = LAB_LAST if variant == 'M2' else LAB_FIRST_LAST
    required = M0_NUMERIC + COMORBIDITY + CATEGORICAL + lab_cols
    absent = sorted(set(required) - set(df.columns))
    if absent:
        raise ValueError(f'{variant} 입력 컬럼 누락: {absent}')

    # 팀 공통 의미: 과거 입원이 없는 경우에만 동반질환 NaN -> 0
    for col in COMORBIDITY:
        bad = df[col].isna() & df['has_prior_admission'].eq(1)
        if bad.any():
            raise ValueError(f'{col}: 과거 입원 기록이 있는데 결측 {int(bad.sum())}건')
        df[col] = df[col].fillna(0)

    # 처방 NaN은 0이 아닌 별도 Unknown 범주
    for col in MEDICATION:
        invalid = df[col].notna() & ~df[col].isin([0, 1])
        if invalid.any():
            raise ValueError(f'{col}: 0/1/NaN 외 값 발견')
        df[col] = df[col].map({0: '0', 1: '1'}).fillna('Unknown')
    df['gender'] = df['gender'].fillna('Unknown').astype(str)

    for col in lab_cols:
        df[col] = pd.to_numeric(df[col], errors='raise')
    features = M0_NUMERIC + COMORBIDITY + lab_cols + CATEGORICAL
    if variant == 'M4':
        # 대체 전 검사값의 결측 정보 생성; 0/1 숫자로 유지
        for col in LAB_FIRST_LAST:
            df[f'{col}_missing'] = df[col].isna().astype('int8')
        features += MISSING
    if len(features) != len(set(features)):
        raise ValueError('중복된 입력 컬럼')
    X = df.loc[:, features].copy()
    for col in features:
        if col not in CATEGORICAL:
            X[col] = pd.to_numeric(X[col], errors='raise')
            if np.isinf(X[col].to_numpy(dtype=float)).any():
                raise ValueError(f'{col}에 무한대 값')
    return X, features


def evaluate(y, p, variant):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {'model': f'{variant}_TabPFN', 'n_samples': len(y),
            'AUROC': roc_auc_score(y, p), 'AUPRC': average_precision_score(y, p),
            'Brier_Score': brier_score_loss(y, p),
            'Precision': precision_score(y, pred, zero_division=0),
            'Recall': recall_score(y, pred, zero_division=0),
            'F1': f1_score(y, pred, zero_division=0),
            'threshold': 0.5, 'TN': int(tn), 'FP': int(fp),
            'FN': int(fn), 'TP': int(tp)}


def main():
    from tabpfn import TabPFNClassifier
    import tabpfn
    import torch

    print('TabPFN:', getattr(tabpfn,'__version__','unknown'), 'Torch:',torch.__version__)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA 미인식: GPU 실행을 확인하세요.')
    print('GPU visible:', torch.cuda.get_device_name(0))
    data = pd.read_csv(DATA)
    split = pd.read_csv(SPLIT)
    if not data['hadm_id'].is_unique:
        raise ValueError('원본 hadm_id 중복')
    if (len(data), data.subject_id.nunique(), int(data[TARGET].sum())) != (8077, 4949, 2047):
        raise ValueError('코호트 8077/4949/2047 기준과 불일치')
    df = load_split(data, split)
    train = df[df['split'].eq('train')].copy()
    val = df[df['split'].eq('validation')].copy()
    OUT.mkdir(parents=True, exist_ok=True)

    metrics, predictions = [], []
    for variant in ('M2', 'M4'):
        print(f'\n[{variant}] features 준비')
        X_train, names = make_features(train, variant)
        X_val, names2 = make_features(val, variant)
        assert names == names2
        y_train = train[TARGET].astype(int).to_numpy()
        y_val = val[TARGET].astype(int).to_numpy()
        print('Train', X_train.shape, 'Validation', X_val.shape,
              'missing train', int(X_train.isna().sum().sum()))
        # v9 API supports raw DataFrames and missing values; no scaling/OHE required.
        # 4 estimators for an initial reproducible pilot; record for comparison.
        clf = TabPFNClassifier(device='cuda', n_estimators=4,
                               random_state=SEED, fit_mode='low_memory',
                               memory_saving_mode='auto')
        clf.fit(X_train, y_train)
        p = clf.predict_proba(X_val)[:, list(clf.classes_).index(1)]
        if not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
            raise ValueError(f'{variant} 확률 NaN/범위 오류')
        metrics.append(evaluate(y_val, p, variant))
        predictions.append(pd.DataFrame({
            'model': f'{variant}_TabPFN',
            'subject_id': val['subject_id'].to_numpy(),
            'hadm_id': val['hadm_id'].to_numpy(),
            TARGET: y_val,
            'risk_probability': p,
        }))
        print(pd.DataFrame([metrics[-1]]).to_string(index=False))
        del clf
        torch.cuda.empty_cache()

    metrics_df = pd.DataFrame(metrics)
    preds_df = pd.concat(predictions, ignore_index=True)
    metrics_df.to_csv(OUT/'tabpfn_validation_metrics.csv', index=False)
    preds_df.to_csv(OUT/'tabpfn_validation_predictions.csv', index=False)
    (OUT/'tabpfn_run_config.json').write_text(json.dumps({
        'algorithm': 'TabPFNClassifier', 'n_estimators': 4,
        'device': 'cuda', 'fit_mode': 'low_memory', 'seed': SEED,
        'split_file': str(SPLIT.relative_to(ROOT)),
        'variables': {'M2': M0_NUMERIC + COMORBIDITY + LAB_LAST + CATEGORICAL,
                      'M4': M0_NUMERIC + COMORBIDITY + LAB_FIRST_LAST + CATEGORICAL + MISSING},
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n저장 완료:', OUT/'tabpfn_validation_metrics.csv',
          OUT/'tabpfn_validation_predictions.csv', sep='\n')


if __name__ == '__main__':
    main()
