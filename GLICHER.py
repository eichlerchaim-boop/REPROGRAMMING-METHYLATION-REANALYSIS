import pandas as pd
import requests
import gzip
import warnings

# התעלמות מאזהרות של Pandas על שמות עמודות כפולים בזמן העיבוד
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)


def get_raw_metadata(gse_id="GSE142439"):
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE142nnn/{gse_id}/matrix/{gse_id}_series_matrix.txt.gz"
    print("Downloading raw metadata from GEO...")
    response = requests.get(url)
    content = gzip.decompress(response.content).decode('utf-8')

    lines = content.split('\n')
    meta_lines = [l for l in lines if l.startswith('!Sample_')]

    # יצירת טבלה והפיכתה (Transpose) כך שהדגימות יהיו שורות
    df_meta = pd.DataFrame([l.split('\t') for l in meta_lines]).set_index(0).T

    # הסרת סימן הקריאה (!) משמות העמודות
    df_meta.columns = [str(c).strip('!') for c in df_meta.columns]

    # ניקוי מרכאות כפולות שעוטפות את הטקסט בקבצי GEO
    df_meta = df_meta.applymap(lambda x: str(x).strip('"') if pd.notna(x) else x)

    return df_meta


def clean_geo_metadata_robust(df):
    print("Cleaning and parsing characteristics columns...")
    df_clean = df.copy()
    new_columns = {}

    # מעבר מספרי על העמודות כדי להימנע מבעיית השמות הכפולים (KeyError)
    for i in range(len(df_clean.columns)):
        col_name = str(df_clean.columns[i])

        if 'characteristics' in col_name.lower():
            col_data = df_clean.iloc[:, i]
            valid_data = col_data.dropna().astype(str)
            valid_data = valid_data[valid_data.str.contains(':')]

            if not valid_data.empty:
                # חילוץ שם המאפיין מהשורה הראשונה התקינה (למשל 'age')
                first_val = valid_data.iloc[0]
                new_name = first_val.split(':')[0].strip()

                # חילוץ הערך עצמו (למשל '61')
                new_columns[new_name] = col_data.apply(
                    lambda x: str(x).split(':', 1)[-1].strip() if pd.notna(x) and ':' in str(x) else x
                )

    # הוספת העמודות החדשות והנקיות לטבלה
    for name, data in new_columns.items():
        df_clean[name] = data

    # מחיקת העמודות המקוריות ("Sample_characteristics_ch1")
    df_clean = df_clean.loc[:, ~df_clean.columns.duplicated()]
    cols_to_drop = [c for c in df_clean.columns if 'characteristics' in str(c).lower()]
    df_clean = df_clean.drop(columns=[c for c in cols_to_drop if c in df_clean.columns])

    return df_clean


if __name__ == "__main__":
    # 1. משיכת הנתונים הגולמיים
    raw_meta = get_raw_metadata()

    # 2. סידור וניקוי
    final_meta = clean_geo_metadata_robust(raw_meta)

    # 3. בחירת העמודות החשובות להצגה
    cols_to_show = ['Sample_title', 'individual', 'age', 'treatmentstatus', 'dnamage', 'dnamageskinbloodclock']
    available_cols = [c for c in cols_to_show if c in final_meta.columns]

    print("\n" + "=" * 80)
    print("FINAL METADATA (16 Samples):")
    print("=" * 80)
    # הדפסת כל 16 השורות עם העמודות הרלוונטיות
    print(final_meta[available_cols].to_string(index=False))

    # 4. שמירת התוצאה כקובץ CSV מוכן לעבודה
    output_filename = "GSE142439_full_metadata_clean.csv"
    final_meta.to_csv(output_filename, index=False)
    print(f"\nMetadata successfully saved to: {output_filename}")