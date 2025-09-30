import argparse
from pathlib import Path
import pymupdf
from helpers import PDF_DIR

def pdf_to_txt(output_dir: Path):
    '''将PDF文件转换为文本文件，并保存到指定目录'''
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = list(PDF_DIR.glob("*.pdf")) + list(PDF_DIR.glob("*.PDF")) # 所有pdf文件路径
    existing_txt_files = {f.stem for f in output_dir.glob("*.txt")} # 已存在的txt文件名集合
    for pdf_file in pdf_files:
        txt_file = output_dir / f"{pdf_file.stem}.txt" # 对应的txt文件路径
        if pdf_file.stem in existing_txt_files:
            continue
        try:
            text = ""
            with pymupdf.open(pdf_file) as doc:
                for page in doc:
                    text += page.get_text() # 获取每一页的文本内容
            txt_file.write_text(text, encoding='utf-8')
        except Exception:
            pass

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output_dir', type=Path, help='Directory to save text files')
    args = parser.parse_args()
    pdf_to_txt(args.output_dir)

if __name__ == "__main__":
    main()