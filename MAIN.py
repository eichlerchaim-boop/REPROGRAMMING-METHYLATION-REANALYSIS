import pandas as pd
import io
import requests
import gzip


def get_gse142439_data():
    gse_id = "GSE142439"
    # הקישור הישיר לקובץ הנתונים (Matrix) - כאן נמצאים ה-16 דגימות
    matrix_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE142nnn/{gse_id}/matrix/{gse_id}_series_matrix.txt.gz"

    print(f"Downloading data for {gse_id} (16 samples)...")
    response = requests.get(matrix_url)
    content = gzip.decompress(response.content).decode('utf-8')

    # פיצול הקובץ למטה-דאטה ולנתונים
    lines = content.split('\n')
    meta_lines = [l for l in lines if l.startswith('!Sample_')]
    data_start_idx = next(i for i, l in enumerate(lines) if l.startswith('"ID_REF"'))

    # 1. יצירת טבלת מטה-דאטה (16 שורות)
    df_meta = pd.DataFrame([l.split('\t') for l in meta_lines]).set_index(0).T
    df_meta.columns = [c.strip('!') for c in df_meta.columns]

    # 2. יצירת טבלת המתילציה (מטריצה של ה-Probes מול הדגימות)
    data_body = '\n'.join(lines[data_start_idx:])
    df_data = pd.read_csv(io.StringIO(data_body), sep='\t').set_index('ID_REF')

    # הסרת שורת ה-Footer אם קיימת
    df_data = df_data.dropna(how='all')

    return df_meta, df_data


# הרצה
metadata, methylation_data = get_gse142439_data()

print(f"\nMetadata shape: {metadata.shape}")  # אמור להיות (16, X)
print(f"Data shape: {methylation_data.shape}")  # אמור להיות (~850k probes, 16 samples)

# שמירה לקבצים
metadata.to_csv("GSE142439_metadata_clean.csv")
methylation_data.to_csv("GSE142439_beta_values.csv")

print("\nDone! Files saved.")