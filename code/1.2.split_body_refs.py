import re
import polars as pl
from typing import Optional, Tuple
import time

from helpers import *

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--file_type", type=str, choices=["pdf", "xml"], default="xml")
args = parser.parse_args()


COMPILED_PATTERNS = {
    # \b 是一个 单词边界 的断言
    'ref_header_patterns': [re.compile(r'\b(R\s*E\s*F\s*E\s*R\s*E\s*N\s*C\s*E\s*S|BIBLIOGRAPHY|LITERATURE CITED|WORKS CITED|CITED WORKS)\b[:\s]*', re.IGNORECASE)],
    # 匹配以引文标记开头的行的通用模式，例如 [1], (1), 1., 1) 或行首的数字
    'citation_pattern': re.compile(r'^\s*(\[\d+\]|\(\d+\)|\d+\.|\d+\)|\d+(?=\s|$))\s*'),
    # 专门用于匹配第一个引文（即序号为1）的模式列表
    'first_citation_patterns': [
        re.compile(r'^\s*\[1\]\s*'), # 匹配 [1]
        re.compile(r'^\s*\(1\)\s*'), # 匹配 (1)
        re.compile(r'^\s*1\.\s*'),   # 匹配 1.
        re.compile(r'^\s*1\)\s*'),   # 匹配 1)
        re.compile(r'^\s*1(?=\s|$)') # 匹配数字1后跟空格或行尾
        ],
}

def find_last_reference_header(text: str, header_patterns: list[re.Pattern]) -> Optional[int]:
    '''在给定的文本中查找最后一个参考文献部分的标题，并返回其起始索引。'''
    last_match_idx = None # 初始化最后一个匹配的索引为 None
    for pattern in header_patterns:
        matches = list(pattern.finditer(text))
        if matches:
            # 更新 last_match_idx 为最后一个匹配项的起始位置
            last_match_idx = matches[-1].start()
    return last_match_idx

def find_last_first_citation(text: str) -> Optional[int]:
    """
    在文本中查找最后一个以"[1]"、"1."等格式开始的引文块，并返回其所在的行号。
    这是一种启发式方法，用于定位可能是参考文献列表开始的地方。
    :param text: 待搜索的文本字符串。
    :return: 最后一个匹配引文块的起始行号；如果未找到，则返回 None。
    """
    lines = text.splitlines()  # 将文本按行分割成列表
    last_match_line = None  # 初始化最后一个匹配的行号为 None

    for line_num, line in enumerate(lines):
        line = line.strip()
        # 遍历用于匹配第一个引文的模式
        for pattern in COMPILED_PATTERNS['first_citation_patterns']:
            # 检查当前行是否以引文模式 "1" 开头
            if pattern.match(line):
                # 如果匹配，则查看接下来的几行以确认这是否真是一个引文列表, 例如[x], (x), x., x)
                next_lines = lines[line_num:line_num+3]
                if any(COMPILED_PATTERNS['citation_pattern'].match(l.strip()) for l in next_lines[1:]):
                    last_match_line = line_num
                break
    # 返回找到的最后一个匹配行号
    return last_match_line

def find_reference_start(text: str) -> Optional[int]:
    """
    在没有直接找到reference单词的情况下, 使用多种启发式方法在文本中定位参考文献部分的起始行号。
    :param text: 待搜索的文本字符串。
    :return: 参考文献部分的起始行号；如果未找到，则返回 None。
    """
    lines = text.splitlines()  # 将文本按行分割

    # 在文本中查找最后一个以"[1]"、"1."等格式开始的引文块
    last_first_citation = find_last_first_citation(text)
    if last_first_citation is not None:
        return last_first_citation  # 如果找到，返回结果

    # 如果找序号方法失败，则从文本的后半部分开始搜索
    start_search_idx = int(len(lines) * 0.5)
    for i in range(start_search_idx, len(lines)):
        line = lines[i].strip()
        # 如果符合通用的引文格式
        if COMPILED_PATTERNS['citation_pattern'].match(line):
            # 检查当前行及后两行，确认是否有多行符合引文格式
            next_lines = lines[i:i+3] # 这里应该改成后一行到后三行
            # 如果在3行内至少有2行是引文格式，则认为找到了一个引文块
            if sum(1 for l in next_lines if COMPILED_PATTERNS['citation_pattern'].match(l.strip())) >= 2:
                # 从当前行向前追溯最多10行，找到引文块的真正起始位置
                for j in range(i, max(-1, i-10), -1):
                    # 找到第一个不符合引文格式的行
                    if not COMPILED_PATTERNS['citation_pattern'].match(lines[j].strip()):
                        # 那么它的下一行就是参考文献的开始
                        return j + 1
                # 如果向前10行都符合引文格式，则将起始位置定为向前10行处
                return max(0, i-10)

    # 如果所有方法都失败，则返回 None
    return None

def split_text_and_references(text: str) -> Tuple[str, str]:
    """将完整的文本分割成正文和参考文献两部分。找三次, 找到最前面的一个reference
    :param text: 完整的文本字符串
    :return: (正文, 参考文献)
    """
    text_len = len(text)  # 获取文本长度
    # 假设reference部分在文本的后x%
    thr_len = int(text_len * 0.10)
    header_idx = find_last_reference_header(text, COMPILED_PATTERNS['ref_header_patterns'])
    # 最后一个标题
    if header_idx is not None:
        # 嵌套, 向前追溯，试图找到最早的一个作为分割点。
        # 倒数第二标题
        header_idx2 = find_last_reference_header(text[:header_idx].strip(), COMPILED_PATTERNS['ref_header_patterns'])
        if header_idx2 is not None and header_idx2 > thr_len:
            # 倒数第三标题
            header_idx3 = find_last_reference_header(text[:header_idx2].strip(), COMPILED_PATTERNS['ref_header_patterns'])
            if header_idx3 is not None and header_idx3 > thr_len:
                # 倒数第四标题
                header_idx4 = find_last_reference_header(text[:header_idx3].strip(), COMPILED_PATTERNS['ref_header_patterns'])
                if header_idx4 is not None and header_idx4 > thr_len:
                    # # 倒数第五标题
                    # header_idx5 = find_last_reference_header(text[:header_idx4].strip(), COMPILED_PATTERNS['ref_header_patterns'])
                    # if header_idx5 is not None and header_idx5 > thr_len:
                    #     return text[:header_idx5].strip(), text[header_idx5:].strip()

                    return text[:header_idx4].strip(), text[header_idx4:].strip()
                return text[:header_idx3].strip(), text[header_idx3:].strip()
            return text[:header_idx2].strip(), text[header_idx2:].strip()

        return text[:header_idx].strip(), text[header_idx:].strip()

    # 如果没有找到明确的标题，则使用启发式方法按引文格式定位
    ref_start_line = find_reference_start(text)

    if ref_start_line is not None:
        lines = text.splitlines()  # 按行分割文本
        body = '\n'.join(lines[:ref_start_line])  # 起始行之前为正文
        refs = '\n'.join(lines[ref_start_line:])  # 起始行及之后为参考文献
        return body.strip(), refs.strip()

    # 如果所有方法都失败，则认为整个文本都是正文，参考文献为空
    return text.strip(), ''

def get_splits(df: pl.DataFrame) -> pl.DataFrame:
    """对 DataFrame 中的每一行文本应用分割逻辑，生成 'body' 和 'ref' 列。"""
    bodies, refs = [], []
    for raw_text in df['text']:
        # 调用分割函数
        main, ref = split_text_and_references(raw_text)
        # 将分割结果添加到列表中
        bodies.append(main)
        refs.append(ref)
    # 将列表作为新列添加到 DataFrame 中
    return df.with_columns(pl.Series('body', bodies), pl.Series('ref', refs))


def tidy_xml() -> pl.DataFrame:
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


def main():
    if args.file_type == "pdf":
        # 从指定路径加载原始文本数据
        text_df = get_df(f'{TMP_DIR}/train_parse')
        # ====== 1. 分割 正文 和 参考文献 ======
        # 1.1 找"REFERENCES", "BIBLIOGRAPHY"这种标题
        # 1.2 如果没有找到标题，则使用启发式方法, 寻找引文的数字[1], 1., (2)
        df = get_splits(text_df)
        df.write_parquet(f'{TMP_DIR}/splitted.parquet')  # 保存分割后的结果
    elif args.file_type == "xml":
        text_df = tidy_xml()

        df = get_splits(text_df)
        df.write_parquet(f'{TMP_DIR}/xml_splitted.parquet')


if __name__=='__main__': main()