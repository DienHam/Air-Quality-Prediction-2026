# Báo cáo LaTeX — Chronos-2 & TimesFM-3

Nguồn: `main.tex`, `references.bib`.

## Biên dịch

Khuyến nghị **XeLaTeX** (Unicode tiếng Việt):

```bash
cd reports/latex/foundation-fm
xelatex main
biber main
xelatex main
xelatex main
```

Hoặc:

```bash
latexmk -xelatex main.tex
```

Font mặc định: Times New Roman / Arial / Consolas (Windows). Nếu thiếu font, sửa `\setmainfont` trong `main.tex`.

## Nội dung chính

1. Kiến trúc Chronos-2 và TimesFM-3  
2. Protocol thí nghiệm zero-shot trên PM2.5 Hà Nội  
3. Kết quả smoke (`n=500`) + đối chiếu LightGBM V2  
4. Triển khai live (`infer_dispatch`, Atlas `/jobs/predict`)
