import re
import polars as pl
from typing import Optional, Tuple
import time
import pickle
from pathlib import Path

from helpers import *
import os
import sys

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--position", type=str, choices=["body", "ref", "text"], default="body")
args = parser.parse_args()

ver = "3.1"

def tidy_extraction(df) -> pl.DataFrame:
    REGEX_IDS = (
        r"(?i)\b(?:"
        r"CHEMBL\d{1,7}|"
        r"E-GEOD-\d+|E-PROT-\d+|E-MTAB-\d+|E-MEXP-\d+|EMPIAR-\d{5}|"
        r"ENSBTAG\d+|ENSOARG\d+|"
        r"ENSMMUT\d+|"
        r"EPI_ISL_\d{5,}|EPI\d{6,7}|"
        r"HPA\d+|CP\d{6}|IPR\d{6}|PF\d{5}|BX\d{6}|KX\d{6}|K0\d{4}|CAB\d{6}|"
        r"NC_\d{6}\.\d{1}|NM_\d{9}|"
        r"PRJNA\d+|PRJEB\d+|PRJDB\d+|PXD\d+|SAMN\d+|"
        r"GSE\d+|GSM\d+|"
        r"PDB\s?[1-9][A-Z0-9]{3}|"
        r"HMDB\d+|"
        r"(?:STH|ERR|DRR|DRX|DRP|ERP|ERX)\d+|"
        r"phs\d{6}(?:\.v\d{1,2}\.p\d{1,2})?|"
        r"[1-5]\.(?:10|20|30|40|50|60|70|80|90)\.\d{2,4}\.\d{2,4}|"
        r"CVCL_[A-Z0-9]{4}"
        r")"
    )

    df = (
        df
        # 从'text'列（全文）中提取所有符合正则表达式的字符串
        .with_columns(
            pl.col(args.position).str.extract_all(REGEX_IDS).alias('match')
        )
        .explode('match')  # 展开匹配项
        .drop_nulls('match')  # 删除空匹配
        # 清洗匹配到的字符串
        .with_columns(
            pl.col('match').str.replace_all(r'\s+', '') # 去除所有空白字符
                           .str.replace(r'[^A-Za-z0-9]+$', '') # 去除尾部非字母数字字符
                           .str.replace(r'(?i)^PDB', '') # 新加的: 去除 PDB 前缀, (?i)是让匹配项忽略大小写
                           .alias('dataset_id')
        )
        .group_by(cols2)
        .agg('match')  # 分组聚合
        .with_columns(pl.lit(args.position).alias('position'))
        .with_columns(pl.col('match').list.unique())
    )

    return df

# ===== RUN =====
submission_cols = ['article_id', 'dataset_id', 'type']
cols1 = ['article_id', 'dataset_id', 'position']
cols2 = ['article_id', 'dataset_id']

text_df = get_df(f'{TMP_DIR}/train_parse') # cols: ["article_id", "text"]
df = pl.read_parquet(f'{TMP_DIR}/splitted.parquet')

df = tidy_extraction(df)
df.write_parquet(f'{TMP_DIR}/acc_{args.position}_tidy_df.parquet') # cols: [article_id, dataset_id, match, position]
print(f"After tidy_extraction, {df.shape[0]} rows")

# 简单判断 Primary 和 Secondary
df = assume_type(df)

# 保存 submission.csv
submission_df = df.select(submission_cols)
submission_df.with_row_index(name='row_id').write_csv(f'{OUTPUT_DIR}/submission_{ver}.acc_{args.position}_retrieval.csv')

if not IS_KAGGLE_SUBMISSION:
    print("宽松模式")
    results = evaluate(submission_df, on=cols2, suffix=f'_{ver}.acc_{args.position}_lenient', save_errors_path=TMP_DIR)
    for r in results: print(r)

    print("严格模式")
    results = evaluate(submission_df, on=submission_cols, suffix=f'_{ver}.acc_{args.position}_strict', save_errors_path=TMP_DIR)
    for r in results: print(r)
