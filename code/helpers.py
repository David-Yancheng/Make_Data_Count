import logging, os, kagglehub, inspect
from pathlib import Path
import polars as pl
import pandas as pd
import os

IS_KAGGLE_ENV = sum(['KAGGLE' in k for k in os.environ]) > 0
IS_KAGGLE_SUBMISSION = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))
if IS_KAGGLE_ENV:
    COMP_DIR = Path(('/kaggle/input/make-data-count-finding-data-references' if IS_KAGGLE_SUBMISSION else kagglehub.competition_download('make-data-count-finding-data-references')))
    PDF_DIR = COMP_DIR / ('test' if IS_KAGGLE_SUBMISSION else 'train') / 'PDF'
    XML_DIR = COMP_DIR / ('test' if IS_KAGGLE_SUBMISSION else 'train') / 'XML'
    WORKING_DIR = Path(('/kaggle/working/' if IS_KAGGLE_ENV else '.working/'))
else:
    COMP_DIR = Path('./input/make-data-count-finding-data-references')
    PDF_DIR = COMP_DIR / 'train' / 'PDF'
    XML_DIR = COMP_DIR / 'train' / 'XML'

TMP_DIR = f"./output/lb548_train" if not IS_KAGGLE_ENV else f"/tmp"
OUTPUT_DIR = f"./output/lb548_train" if not IS_KAGGLE_ENV else f"/kaggle/working"
MY_OTHER_DATA_DIR = f"./input" if not IS_KAGGLE_ENV else f"/kaggle/input/mdc2025-otherdata"
INPUT_DIR = f"./input" if not IS_KAGGLE_ENV else f"/kaggle/input"
LLM_MODEL1_DIR = f"./input/qwen2.5-32b-instruct-awq" if not IS_KAGGLE_ENV else f"/kaggle/input/qwen2.5/transformers/32b-instruct-awq/1"


DOI_LINK = 'https://doi.org/'

DEFAULT_LOG_LEVEL = os.getenv("LOG_LEVEL", "DEBUG").upper() if not IS_KAGGLE_SUBMISSION else "WARNING"
LOG_FILE_PATH = os.getenv("LOG_FILE", "logs/project.log")
LOG_DIR = Path(LOG_FILE_PATH).parent

LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FORMAT = "%(levelname)s %(asctime)s  [%(filename)s:%(lineno)d - %(funcName)s()] %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

def is_doi_link(name: str) -> pl.Expr:
    return pl.col(name).str.starts_with(DOI_LINK)

def string_normalization(name: str) -> pl.Expr:
    '''去除非ASCII字符和特定的DOI格式。'''
    return pl.col(name).str.normalize("NFKC").str.replace_all(r"[^\p{Ascii}]", '').str.replace_all(r"https?://zenodo\.org/record/(\d+)", r" 10.5281/zenodo.$1 ")

def get_df(parse_dir: str):
    """
    从指定目录读取所有.txt文件，并将它们加载到一个Polars DataFrame中。
    每个文件对应DataFrame中的一行，包含'article_id'和'text'两列。
    """
    records = []
    txt_files = list(Path(parse_dir).glob('*.txt'))
    for txt_file in txt_files:
        id_ = txt_file.stem
        with open(txt_file, 'r') as f:
            text = f.read()
        records.append({'article_id': id_, 'text': text})
    return pl.DataFrame(records).with_columns(string_normalization('text').alias('text'))

def assume_type(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.with_columns(
            pl.when(
                is_doi_link('dataset_id') # DOI链接
                .or_(pl.col('dataset_id').str.starts_with('SAMN')) # SAMN开头
                # .or_(pl.col('dataset_id').str.starts_with('EPI_ISL_')) # EPI_ISL_开头
                )
                .then(pl.lit('Primary'))
                .otherwise(pl.lit('Secondary'))
                .alias('type')
            )
    )


import polars as pl
from typing import Optional

def score_and_analyze_errors(
    df: pl.DataFrame,
    gt: pl.DataFrame,
    on: list[str],
    tag: str = 'all',
    save_errors_path: Optional[str] = None,
    suffix: str = '',
    article_missing_map: Optional[pl.DataFrame] = None,  # 新增参数
) -> str:
    """
    使用外部传入的 article_missing_map 来固定文章正/负划分：
      - has_missing=True  -> 负样本（仅当预测命中 Missing 的 dataset_id 时记 FP）
      - has_missing=False -> 正样本（按常规计算 TP、FP、FN）

    其余：与原逻辑一致（含错误分析与可选保存）。
    """
    # --- 0) 构建/对齐 has_missing 标记 ---
    if article_missing_map is None:
        # 兜底：若未传入，则基于当前 gt 构建（不推荐，仅为兼容）
        article_missing_map = gt.group_by("article_id").agg(
            (pl.col("type") == "Missing").any().alias("has_missing")
        )

    # 给 df / gt 都贴上 has_missing 标记；df 里缺失的文章默认 False（当作正样本）
    df = df.join(article_missing_map, on="article_id", how="left").with_columns(
        pl.col("has_missing").fill_null(False)
    )
    gt = gt.join(article_missing_map, on="article_id", how="left")

    # --- 1) 固定的文章正/负划分 ---
    gt_pos = gt.filter(~pl.col("has_missing"))
    gt_neg = gt.filter(pl.col("has_missing") & (pl.col("type") == "Missing"))  # 只保留 Missing 行

    df_pos = df.filter(~pl.col("has_missing"))
    df_neg = df.filter(pl.col("has_missing"))

    # --- 2) 正样本：TP / FP_pos / FN_pos ---
    hits_pos = gt_pos.join(df_pos, on=on, how="inner")
    tp = hits_pos.height

    fp_pos_count = df_pos.height - tp
    fn_pos_count = gt_pos.height - tp

    # --- 3) 负样本：仅当命中 Missing 的 dataset_id 时记 FP_neg ---
    # 通过在 (article_id, dataset_id) 上 inner join 实现“只在命中 Missing id 时记 FP”
    fp_neg_hits = (
        gt_neg.select(["article_id", "dataset_id"])
        .join(
            df_neg.select(["article_id", "dataset_id", "type"]),
            on=["article_id", "dataset_id"],
            how="inner",
        )
    )
    fp_neg_count = fp_neg_hits.height

    # --- 4) 增强版错误分析与保存（保持原有结构，适配新的正/负划分） ---
    if save_errors_path:
        error_dfs = []

        # 案例 0: 正样本的真阳性（TP）——仅用于报告，不影响计分
        # 取预测侧(df_pos)的值作为“预测值（也是标签）”
        tp_samples_for_report = (
            df_pos.join(gt_pos, on=on, how="inner")
            .select(["article_id", "dataset_id", "type"])
            .with_columns(
                pl.lit("tp").alias("reason"),
                pl.lit(None, dtype=pl.String).alias("fp_reason"),
                pl.lit(None, dtype=pl.String).alias("fn_reason"),
            )
        )
        if tp_samples_for_report.height > 0:
            error_dfs.append(tp_samples_for_report)

        # 案例 1: 正样本的假阳性（预测有但真值没有，完全匹配维度）
        fp_pos_samples = df_pos.join(gt_pos, on=on, how="anti")
        if fp_pos_samples.height > 0:
            # 判断是 dataset_id 错还是 type 错：看 gt 同文是否存在该 dataset_id
            gt_datasets_per_article = gt_pos.group_by("article_id").agg(
                pl.col("dataset_id").unique().alias("gt_datasets")
            )
            fp_pos_analysis = (
                fp_pos_samples.join(gt_datasets_per_article, on="article_id", how="left")
                .with_columns(
                    pl.when(pl.col("dataset_id").is_in(pl.col("gt_datasets")))
                    .then(pl.lit("fp_type_error"))
                    .otherwise(pl.lit("fp_dataset_error"))
                    .alias("fp_reason")
                )
                .drop("gt_datasets")
            )
            error_dfs.append(
                fp_pos_analysis.with_columns(
                    pl.lit("fp_pos").alias("reason"),
                    pl.lit(None, dtype=pl.String).alias("fn_reason"),
                )
            )

        # 案例 2: 正样本的假阴性（真值有但预测没有）
        fn_pos_samples = gt_pos.join(df_pos, on=on, how="anti")
        if fn_pos_samples.height > 0:
            df_datasets_per_article = df_pos.group_by("article_id").agg(
                pl.col("dataset_id").unique().alias("df_datasets")
            )
            fn_pos_analysis = (
                fn_pos_samples.join(df_datasets_per_article, on="article_id", how="left")
                .with_columns(
                    pl.when(pl.col("dataset_id").is_in(pl.col("df_datasets")))
                    .then(pl.lit("fn_type_error"))
                    .otherwise(pl.lit("fn_dataset_error"))
                    .alias("fn_reason")
                )
                .drop("df_datasets")
            )
            error_dfs.append(
                fn_pos_analysis.with_columns(
                    pl.lit("fn_pos").alias("reason"),
                    pl.lit(None, dtype=pl.String).alias("fp_reason"),
                )
            )

        # 案例 3: 负样本的假阳性（仅命中 Missing 的 dataset_id 才计入）
        if fp_neg_count > 0:
            fp_neg_samples = fp_neg_hits.select(
                pl.col("article_id"),
                pl.col("dataset_id"),
                pl.col("type"),  # 预测的 type
            )
            error_dfs.append(
                fp_neg_samples.with_columns(
                    pl.lit("fp_neg").alias("reason"),
                    pl.lit(None, dtype=pl.String).alias("fp_reason"),
                    pl.lit(None, dtype=pl.String).alias("fn_reason"),
                )
            )

        if error_dfs:
            all_errors = pl.concat(error_dfs, how="diagonal")

            gt_context = (
                gt.group_by("article_id")
                .agg(pl.struct(["dataset_id", "type"]).alias("ground_truth_labels"))
                .with_columns(
                    pl.col("ground_truth_labels")
                    .map_elements(
                        lambda labels: str(
                            [
                                {"dataset_id": l["dataset_id"], "type": l["type"]}
                                for l in labels
                            ]
                        ),
                        return_dtype=pl.String,
                    )
                    .alias("ground_truth_labels")
                )
            )

            error_report = (
                all_errors.join(gt_context, on="article_id", how="left")
                .rename({"dataset_id": "error_dataset_id", "type": "error_type"})
                .select(
                    "article_id",
                    "error_dataset_id",
                    "error_type",
                    "reason",
                    "fp_reason",
                    "fn_reason",
                    "ground_truth_labels",
                )
            )

            error_report.write_csv(f"{save_errors_path}/error_report_{tag}{suffix}.csv")
            # print(f"✅ 增强版错误分析报告已保存至: {save_errors_path}/error_report_{tag}{suffix}.csv")

    # --- 5) 汇总并计算 F1 ---
    total_fp = fp_pos_count + fp_neg_count
    if fp_neg_count > 0:
        print(f"FP Neg: {fp_neg_count}")

    denominator = (2 * tp + total_fp + fn_pos_count)
    f1 = 2 * tp / denominator if denominator != 0 else 0.0
    return f"{tag} - f1: {f1:.4f} [TP:{tp}/FP:{total_fp}/FN:{fn_pos_count}]"


def evaluate(
    df: pl.DataFrame,
    on: list[str] = ['article_id', 'dataset_id'],
    save_errors_path: str = './output/lb548_train',
    suffix: str = ''
):
    """
    在调用评分前，先用全量 gt 构建 (article_id, has_missing)，并传入评分函数；
    子集评估（doi / 非doi）也共享这一映射，确保 FP 判定规则一致。
    """
    if save_errors_path:
        os.makedirs(save_errors_path, exist_ok=True)

    gt = pl.read_csv(COMP_DIR / 'train_labels.csv')

    # 1) 生成两列映射: article_id, has_missing
    article_missing_map = gt.group_by("article_id").agg(
        (pl.col("type") == "Missing").any().alias("has_missing")
    ).select(["article_id", "has_missing"])

    # 2) 调用：all / doi / 非doi
    return (
        score_and_analyze_errors(
            df, gt, on, 'all', save_errors_path, suffix, article_missing_map
        ),
        score_and_analyze_errors(
            df.filter(is_doi_link('dataset_id')),
            gt.filter(is_doi_link('dataset_id')),
            on, 'doi', save_errors_path, suffix, article_missing_map
        ),
        score_and_analyze_errors(
            df.filter(~is_doi_link('dataset_id')),
            gt.filter(~is_doi_link('dataset_id')),
            on, 'acc', save_errors_path, suffix, article_missing_map
        ),
    )


import polars as pl
use_v4_cols = ["ds_repo", "ds_title", "source", "subjects"]
def read_v4_df(output_type):
    v4_collect_df = pl.read_parquet(f'{MY_OTHER_DATA_DIR}/v4_collect/collect_all.parquet', columns=["ds_name", "ds_repo", "ds_title", "source", "subjects"])
    
    v4_collect_df = (
        v4_collect_df.lazy()
        # 给每行加上原始顺序索引，保证“第一个非空”严格按原表顺序判定
        .with_row_count("_idx")
        .group_by("ds_name", maintain_order=True)
        .agg(
            *[
                pl.col(c)
                .sort_by("_idx")       # 按原始顺序
                .drop_nulls()          # 丢掉空值
                .first()               # 取第一个非空
                .cast(pl.Utf8)         # 保持字符串类型；全空时也不会报错
                .alias(c)
                for c in use_v4_cols
            ]
        )
        .collect(streaming=True)
    )

    v4_collect_df = v4_collect_df.rename({"ds_name": "dataset_id"})
    if output_type == "pandas":
        print(f"v4_collect_df columns: {v4_collect_df.columns}")
        return v4_collect_df.to_pandas()
    else:
        print(f"v4_collect_df columns: {v4_collect_df.columns}")
        return v4_collect_df