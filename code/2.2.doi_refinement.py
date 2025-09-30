import polars as pl
import os
import pandas as pd
import numpy as np
import re
import json
import pickle

from helpers import *

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--position", type=str, choices=["body", "ref", "text"], default="body")
parser.add_argument("--file_type", type=str, choices=["pdf", "xml"], default="pdf")
args = parser.parse_args()

ver = "2.2"

submission_cols = ['article_id', 'dataset_id', 'type']
cols1 = ['article_id', 'dataset_id', 'position']
cols2 = ['article_id', 'dataset_id']


# ===== init df =====
df = pl.read_parquet(f'{TMP_DIR}/doi_{args.file_type}_{args.position}_extracted.parquet')
print(f"DOI数量: {df.shape[0]}")

with open(f'{MY_OTHER_DATA_DIR}/v4_collect/ds_name_unique.pkl', 'rb') as f:
    ds_name_unique = pickle.load(f)
df.filter(pl.col('dataset_id').is_in(ds_name_unique)).select(cols1).write_csv(f'{TMP_DIR}/doi_pos_part4.csv')
df = df.filter(~pl.col('dataset_id').is_in(ds_name_unique))
print(f"根据 match_v4_ds_name 后, 剩余 {df.shape[0]} 个 doi")

df = df.filter(pl.col('dataset_id')=="nothing")
print(f"根据 filter_all 后, 剩余 {df.shape[0]} 个 doi")


# doi_df
doi_df = df.select(cols1)

doi_df = pl.concat([
    doi_df,
    pl.read_csv(f'{TMP_DIR}/doi_pos_part4.csv'),
])

# 简单判断 Primary 和 Secondary
doi_df = assume_type(doi_df)

# 保存 submission.csv
submission_df = doi_df.select(submission_cols)
submission_df.with_row_index(name='row_id').write_csv(f'{OUTPUT_DIR}/submission_{ver}.doi_{args.file_type}_{args.position}_refinement.csv')

if not IS_KAGGLE_SUBMISSION:
    print("宽松模式")
    results = evaluate(submission_df, on=cols2, suffix=f'_{ver}.doi_{args.file_type}_{args.position}_lenient', save_errors_path=TMP_DIR)
    for r in results: print(r) 

    print("严格模式")
    results = evaluate(submission_df, on=submission_cols, suffix=f'_{ver}.doi_{args.file_type}_{args.position}_strict', save_errors_path=TMP_DIR)
    for r in results: print(r)