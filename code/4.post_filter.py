import polars as pl
from helpers import *

ver = "4"

submission_cols = ['article_id', 'dataset_id', 'type']
cols1 = ['article_id', 'dataset_id', 'position']
cols2 = ['article_id', 'dataset_id']


acc_sub_df = pl.concat([
    pl.read_parquet(f'{TMP_DIR}/acc_body_tidy_df.parquet'),
    pl.read_parquet(f'{TMP_DIR}/acc_ref_tidy_df.parquet'),
]).select(cols2)
acc_sub_df = assume_type(acc_sub_df)

doi_sub_df = pl.read_csv(f'{OUTPUT_DIR}/submission_2.3.doi_class.csv').drop("row_id", strict=False)

df = pl.concat([
    doi_sub_df, 
    acc_sub_df,
])
print(f"df len: {df.shape[0]}")

submission_df = df.select(submission_cols)

if not IS_KAGGLE_SUBMISSION:
    print("宽松模式")
    results = evaluate(submission_df, on=cols2, suffix=f'_{ver}_lenient', save_errors_path=TMP_DIR)
    for r in results: print(r) 
    print("严格模式")
    results = evaluate(submission_df, on=submission_cols, suffix=f'_{ver}_strict', save_errors_path=TMP_DIR)
    for r in results: print(r)

submission_df.with_row_index("row_id").write_csv(f"{OUTPUT_DIR}/submission.csv")