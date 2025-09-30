import polars as pl
import os
os.environ["VLLM_LOGGING_LEVEL"] = "WARNING"
import vllm
import torch
from logits_processor_zoo.vllm import MultipleChoiceLogitsProcessor
import pandas as pd
import numpy as np
import re
import json
import pickle

from helpers import *

os.environ["VLLM_USE_V1"] = "0"


SYS_PROMPT_CLASSIFY_DOI = '''
# Role & Task
You are an expert data citation analyst. Your task is to classify a given doi/accession ID from a scientific paper into one of two categories based on the context: **A (Primary Data)** or **B (Secondary Data)**.

## Instructions
1.  **Read the provided abstract** to understand the research context.
2.  **Analyze the citation context** for key linguistic cues.
3.  **Classify the citation** as either **A** or **B** based on the definitions below.
4.  **Output only a single letter: A or B.** Do not output any other text, explanation, or formatting.

## Category Definitions

### **Category A: PRIMARY DATA**
The data was generated, collected,submitted,uploaded or created by the **authors of the current study**. This is *their* data.
*   **Key Phrases:** "we collected", "we generated", "submitted","uploaded","our data", "data are available at [URL/DOI]", 
"data have been deposited", "this study presents", "supplementary data","data have been submitted","data have been uploaded",.

### **Category B: SECONDARY DATA**
The data was produced by **other researchers** or external sources and is being reused or analyzed by the current study's authors.
*   **Key Phrases:** "data were obtained from", "publicly available data", "previously published data", "retrieved from", "downloaded from", "[Dataset Name] dataset", "database", citing a specific external source.

## Decision Framework
Answer these questions based on the **Citation Context**:

1.  **Who is the source of the data?**
    *   If the context implies the **authors themselves** are the source (e.g., "we," "our"), classify as **A**.
    *   If the context names an **external source** (e.g., a repository, another study, a database), classify as **B**.

2.  **What is the action being described?**
    *   **A (Primary)** actions: *depositing, making available, presenting* their own data.
    *   **B (Secondary)** actions: *using, obtaining, accessing, downloading, analyzing* existing data from elsewhere.

## Examples for Pattern Recognition

**Example 1 (Classify as B):**
*   Context: "Three out of four cohorts **used in this study** can be found on The Cancer Imaging Archive (TCIA)24: Canadian benchmark dataset23: https://doi.org/10.7937/K9/TCIA.2017.8oje5q00."
*   **Reasoning:** The authors are describing external datasets they **used** (a Secondary action). The source is TCIA, not themselves.
*   **Output:** B

**Example 2 (Classify as A):**
*   Context: "Additional research data **supporting this publication are available** at 10.25377/sussex.21184705."
*   **Reasoning:** The authors are stating the availability of data that **supports their own publication**. The source is implied to be themselves.
*   **Output:** A

**Example 3 (Classify as B):**
*   Context: "GBIF occurrence data: Vulpes vulpes: https://doi.org/10.15468/dl.wgtneb (28 May 2021)."
*   **Reasoning:** The data is explicitly sourced from an external repository (GBIF). The authors are referring to data they reused.
*   **Output:** B

**Example 4 (Classify as A):**
*   Context: "Data referring to Barbieux et al. (2017; https://doi.org/10.17882/49388) are freely available on SEANOE."
*   **Reasoning:** This is a tricky case. The citation format "(Author et al. Year)" suggests a literature reference. However, the phrase "Data referring to" and the direct data DOI indicate the authors are citing **their own previously published dataset** (from a 2017 paper) that is now available. This is their Primary data.
*   **Output:** A

## Ready for Input
Begin your analysis. Remember: Output only **A** or **B**.
'''.strip()

last_ver = "2.2"
ver = "2.3"

submission_cols = ['article_id', 'dataset_id', 'type']
cols1 = ['article_id', 'dataset_id', 'position']
cols2 = ['article_id', 'dataset_id']

window_col_name = "window_600"

def build_df():
    df = pl.concat([
        (pl.read_csv(f'{OUTPUT_DIR}/submission_{last_ver}.doi_pdf_body_llm_refine.csv').drop("row_id", strict=False)
        .with_columns(pl.lit("body").alias("position"))
        .with_columns(pl.lit("pdf").alias("file_type"))),
        
        (pl.read_csv(f'{OUTPUT_DIR}/submission_{last_ver}.doi_pdf_ref_llm_refine.csv').drop("row_id", strict=False)
        .with_columns(pl.lit("ref").alias("position"))
        .with_columns(pl.lit("pdf").alias("file_type"))),
    ])

    df = pl.concat([
        df,
        (pl.read_csv(f'{OUTPUT_DIR}/submission_{last_ver}.doi_xml_body_llm_refine.csv').drop("row_id", strict=False)
            .with_columns(pl.lit("body").alias("position"))
            .with_columns(pl.lit("xml").alias("file_type"))),
        (pl.read_csv(f'{OUTPUT_DIR}/submission_{last_ver}.doi_xml_ref_llm_refine.csv').drop("row_id", strict=False)
            .with_columns(pl.lit("ref").alias("position"))
            .with_columns(pl.lit("xml").alias("file_type"))),
    ])

    print(f"载入的df, shape: {df.shape}")

    extracted_df = pl.concat([
        pl.read_parquet(f'{TMP_DIR}/doi_pdf_body_extracted.parquet').with_columns(pl.lit("pdf").alias("file_type")),
        pl.read_parquet(f'{TMP_DIR}/doi_pdf_ref_extracted.parquet').with_columns(pl.lit("pdf").alias("file_type")),
    ])

    extracted_df = pl.concat([
        extracted_df,
        pl.read_parquet(f'{TMP_DIR}/doi_xml_body_extracted.parquet').with_columns(pl.lit("xml").alias("file_type")),
        pl.read_parquet(f'{TMP_DIR}/doi_xml_ref_extracted.parquet').with_columns(pl.lit("xml").alias("file_type")),
    ])

    df = df.join(extracted_df.select([*cols1, window_col_name, "abstract", "file_type"]), on=[*cols1, "file_type"], how='left')
    print(f"left join extracted_df, shape: {df.shape}")

    return df


doi_df = build_df()
print("DOI Sub shape:", doi_df.shape)
# ["dataset_id", "ds_repo", "ds_title", "source", "subjects"]
v4_collect_df = read_v4_df("polars")
# add ["ds_repo", "ds_title", "source", "subjects"]
doi_df = doi_df.join(v4_collect_df, on="dataset_id", how="left")


# ===== 加载LLM =====
llm = vllm.LLM(
    LLM_MODEL1_DIR,
    quantization='awq',
    tensor_parallel_size=torch.cuda.device_count(),
    gpu_memory_utilization=0.91,
    trust_remote_code=True,
    dtype="half",
    enforce_eager=True, # 强制使用Eager模式
    max_model_len=8196, # 模型能处理的最大序列长度
    disable_log_stats=True, # 禁用统计日志以保持输出简洁
    enable_prefix_caching=True # 启用前缀缓存以加速具有相同前缀的请求
)

tokenizer = llm.get_tokenizer()

# ===== 加载prompt =====
prompts = []
for i, (article_id, win_text, dataset_id, position, abstract, ds_repo, ds_title, source, subjects) in enumerate(doi_df.select(['article_id', window_col_name, 'dataset_id', 'position', 'abstract', "ds_repo", "ds_title", "source", "subjects"]).to_numpy()):
    location_text = "Body Section" if position=="body" else "References Section"

    user_content = f"""**Paper Abstract:**
{abstract}

**DOI link:**
{dataset_id}

**Location of the DOI:**
{location_text}

**Repository:**
{ds_repo}

**Title:**
{ds_title}

**Source:**
{source}

**Subjects:**
{subjects}

**Context text:**
{win_text}
""".strip()

    messages = [
        {"role": "system", "content": SYS_PROMPT_CLASSIFY_DOI},
        {"role": "user", "content": user_content}
    ]

    prompts.append(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,))

# =====  运行LLM =====
mclp = MultipleChoiceLogitsProcessor(tokenizer, choices=["A", "B"])

outputs = llm.generate(
    prompts,
    vllm.SamplingParams(
        seed=777,
        temperature=0.0,
        skip_special_tokens=True,
        max_tokens=1,
        logits_processors=[mclp],
        logprobs=len(mclp.choices)
    ),
    use_tqdm=True
)

# 解析包含对数概率的输出
logprobs = []
for lps in [output.outputs[0].logprobs[0].values() for output in outputs]:
    logprobs.append({lp.decoded_token: lp.logprob for lp in list(lps)})

logit_matrix = pd.DataFrame(logprobs)[["A", "B"]].values
choices = ["Primary", "Secondary"]

answers = [choices[pick] for pick in np.argmax(logit_matrix, axis=1)]

# 将 answers 加入 doi_df 中的一列, 列名为type
doi_df = doi_df.with_columns(pl.Series("type", answers))
doi_df = doi_df.filter(pl.col("type").is_not_null())
print(f"根据 llm 后, DOI数量为 {doi_df.shape[0]} 个")

# 从doi_df中删除 "ds_repo", "ds_title", "source", "subjects" 四列
doi_df = doi_df.drop(["ds_repo", "ds_title", "source", "subjects"])


submission_df = (
    doi_df
    .sort(submission_cols, descending=False) 
    .unique(subset=cols2, keep="first", maintain_order=True)  # 先排序，再保留第一次出现
    .select(submission_cols)
)

submission_df.with_row_index(name='row_id').write_csv(f'{OUTPUT_DIR}/submission_{ver}.doi_class.csv')

if not IS_KAGGLE_SUBMISSION:
    print("宽松模式")
    results = evaluate(submission_df, on=cols2, suffix=f'_{ver}_lenient', save_errors_path=TMP_DIR)
    for r in results: print(r)
    print("严格模式")
    results = evaluate(submission_df, on=submission_cols, suffix=f'_{ver}_strict', save_errors_path=TMP_DIR)
    for r in results: print(r)