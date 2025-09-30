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
parser.add_argument("--file_type", type=str, choices=["pdf", "xml"], default="pdf")
args = parser.parse_args()

ver = "2.1"

def tidy_extraction(df) -> pl.DataFrame:
    """
    从文本中提取、清洗和过滤数据集标识符（如 DOI 和登录号）。
    :param df: 包含 ['article_id', 'text', 'body', 'ref'] 列的 DataFrame。
    :return: 一个包含提取和清洗后的 'article_id', 'dataset_id', 'match' 列的 DataFrame。
    """
    # ===== 提取 DOI =====
    doi_df = (
        df
        # 提取所有符合 DOI 格式的字符串 (例如 '10.xxxx/xxxxx')
        .with_columns(pl.col(args.position).str.extract_all(r'10\s*\.\s*\d{4,9}\s*/\s*\S+').alias('match'))
        .explode('match') # 将每个匹配项展开成新的一行
        .drop_nulls('match') # 删除没有匹配项的行
        # 清洗匹配到的字符串
        .with_columns(
              pl.col('match').str.replace_all(r'\s+', '') # 去除所有空白字符
                             .str.replace(r'[^A-Za-z0-9]+$', '') # 去除尾部非字母数字字符
                             .str.to_lowercase() # 转换为小写
                             .alias('dataset_id')
          )
        .group_by(cols2)
        .agg('match')  # 按文章ID和清洗后的数据集ID分组，聚合原始匹配项
        .with_columns((DOI_LINK+pl.col('dataset_id')).alias('dataset_id')) # 为数据集ID添加标准的DOI链接前缀
        .with_columns(pl.lit(args.position).alias('position'))
    )

    # ===== REGEX 提取 =====
    REGEX_IDS = r"(?i)\b(?:dryad\.[^\s\"<>]+|pasta\/[^\s\"<>]+)"

    reg_df = (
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
                           .alias('dataset_id')
        )
        .group_by(cols2)
        .agg('match')  # 分组聚合
        # 对 'dryad.' 开头的ID，转换为完整的DOI链接
        .with_columns(
            pl.when(pl.col('dataset_id').str.starts_with('dryad.'))
              .then(f'{DOI_LINK}10.5061/' + pl.col('dataset_id'))
              .otherwise('dataset_id')
              .alias('dataset_id')
        )
        # 对 'pasta/' 开头的ID，转换为完整的DOI链接
        .with_columns(
            pl.when(pl.col('dataset_id').str.starts_with('pasta/'))
              .then(f'{DOI_LINK}10.6073/' + pl.col('dataset_id'))
              .otherwise('dataset_id')
              .alias('dataset_id')
        )
        .with_columns(pl.lit(args.position).alias('position'))
    )

    df = pl.concat([doi_df, reg_df])

    # --- 对合并后的结果进行过滤 ---
    # 过于宽泛的ID，后续会进行过滤
    bad_ids = [f'{DOI_LINK}{e}' for e in ['10.5061/dryad', '10.5281/zenodo', '10.6073/pasta']]
    df = (
        df
        .unique(cols2)  # 去除重复的数据集ID
        .filter(~pl.col('article_id').str.replace('_','/').str.contains(pl.col('dataset_id').str.split(DOI_LINK).list.last().str.escape_regex())) # 过滤掉自引用的情况: article_id 包含了 dataset_id
        .filter(~pl.col('dataset_id').str.contains(pl.col('article_id').str.replace('_','/').str.escape_regex())) # 过滤掉自引用的情况: dataset_id 包含了 article_id
        .filter(~pl.col('dataset_id').str.contains('figshare', literal=True)) # 过滤掉包含 'figshare' 的ID
        .filter(~pl.col('dataset_id').is_in(bad_ids)) # 过滤掉过于宽泛的ID
        .with_columns(pl.col('match').list.unique()) # 确保每个ID关联的原始匹配字符串列表是唯一的
    )

    return df


def get_xml() -> pl.DataFrame:
    xml_files = sorted(XML_DIR.glob("*.xml"))
    print(f"找到 {len(xml_files)} 个 XML 文件")

    # 读取为 (article_id, xml_text) 列表
    rows = []
    for p in xml_files:
        article_id = p.stem  # 去掉 .xml 后缀
        # 按你的方式读取；如果个别文件编码异常，也可把 errors="replace"
        with p.open("r", encoding="utf-8") as f:
            xml_text = f.read()
        rows.append((article_id, xml_text))

    # 构建 Polars DataFrame
    text_df = pl.DataFrame(rows, schema=["article_id", "text"])
    return text_df


def get_context_window(text: str, substring: str, windows_num: int) -> str:
    idx = text.find(substring)  # 查找子字符串的起始位置
    if idx == -1:
        raise ValueError(f"Substring '{substring}' not found in text")  # 如果找不到子字符串,则抛出异常

    # 计算窗口的起始和结束位置，并确保不超出文本边界
    start = max(idx - windows_num, 0)
    end = min(idx + len(substring) + windows_num, len(text))
    # 返回截取的文本片段
    return text[start:end], text[:1000]

def get_window_df(text_df, ids_df, windows_num_list):
    """
    为每个提取到的数据集ID生成一个上下文窗口。
    :param text_df: 包含原始文本的 DataFrame, ['article_id', 'text']。
    :param ids_df: 包含提取出的ID的 DataFrame, ['article_id', 'dataset_id', 'match']。
    :return: 包含 'article_id', 'dataset_id', 'window' 的新 DataFrame。
    """
    # 将ID DataFrame与原始文本 DataFrame 连接起来
    df = ids_df.join(text_df, on='article_id')
    windows_dict = {num: [] for num in windows_num_list}
    abstract_list = []
    # 遍历每一行，获取全文和匹配到的原始字符串列表
    for text, match_ids in df.select('text', 'match').rows():
        # 为每个ID的第一个匹配项生成上下文窗口
        for windows_num in windows_num_list:
            win_text, abstract = get_context_window(text, match_ids[0], windows_num)
            windows_dict[windows_num].append(win_text)
        abstract_list.append(abstract)

    df = df.with_columns(pl.Series('abstract', abstract_list))
    for windows_num, win_text in windows_dict.items():
        df = df.with_columns(pl.Series(f'window_{windows_num}', win_text))
    windows_cols_name = [f'window_{num}' for num in windows_num_list]
    df = df.select('article_id', 'dataset_id', 'position', 'abstract', *windows_cols_name)

    return df


# ===== RUN =====
submission_cols = ['article_id', 'dataset_id', 'type']
cols1 = ['article_id', 'dataset_id', 'position']
cols2 = ['article_id', 'dataset_id']

if args.file_type == "pdf":
    text_df = get_df(f'{TMP_DIR}/train_parse') # cols: ["article_id", "text"]
    df = pl.read_parquet(f'{TMP_DIR}/splitted.parquet')

elif args.file_type == "xml":
    text_df = get_xml()
    df = pl.read_parquet(f'{TMP_DIR}/xml_splitted.parquet')

df = tidy_extraction(df)
# **get_id得到的doi的结果中, 只有很少的FN, 仅仅因为两种情况: 不存在 和 链接中间换行了**
df.write_parquet(f'{TMP_DIR}/doi_{args.file_type}_{args.position}_tidy_df.parquet') # cols: [article_id, dataset_id, match, position]
print(f"After tidy_extraction, {df.shape[0]} rows")

# ====== 为提取的ID创建上下文 ======
windows_num_list = [50, 100, 150, 200, 400, 600, 800]
df = get_window_df(text_df, df, windows_num_list)
df.write_parquet(f'{TMP_DIR}/doi_{args.file_type}_{args.position}_extracted.parquet') # cols: [article_id, dataset_id, position, 'abstract', window_100, window_200, ...]

# 简单判断 Primary 和 Secondary
df = assume_type(df)

# 保存 submission.csv
submission_df = df.select(submission_cols)
submission_df.with_row_index(name='row_id').write_csv(f'{OUTPUT_DIR}/submission_{ver}.doi_{args.file_type}_{args.position}_retrieval.csv')

if not IS_KAGGLE_SUBMISSION:
    print("宽松模式")
    results = evaluate(submission_df, on=cols2, suffix=f'_{ver}.doi_{args.file_type}_{args.position}_lenient', save_errors_path=TMP_DIR)
    for r in results: print(r)

    print("严格模式")
    results = evaluate(submission_df, on=submission_cols, suffix=f'_{ver}.doi_{args.file_type}_{args.position}_strict', save_errors_path=TMP_DIR)
    for r in results: print(r)
