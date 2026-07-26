import pandas as pd
from biolearn.model_gallery import ModelGallery


# ---------------------------------------------------------
# הפתרון: מחלקה קטנה שעוטפת את הטבלה כדי ש-biolearn תזהה אותה
# ---------------------------------------------------------
class LocalDataset:
    def __init__(self, dataframe):
        # biolearn מחפשת את המאפיין הזה בדיוק
        self.dnam = dataframe


# 1. קריאת טבלת ה-Beta values המקומית
print("Loading local methylation data...")
local_methylation_df = pd.read_csv("GSE142439_beta_values.csv", index_col=0)

# עטיפת הטבלה באובייקט שיצרנו
my_dataset = LocalDataset(local_methylation_df)

# 2. אתחול הגלריה ומשיכת השעון
gallery = ModelGallery()
exact_model_name = "Horvathv2"  # שעון Skin & Blood

print(f"\nCalculating epigenetic age using {exact_model_name}...")

try:
    # 3. חישוב: עכשיו אנחנו מעבירים את האובייקט העטוף
    clock = gallery.get(exact_model_name, imputation_method="none")
    predicted_ages = clock.predict(my_dataset)

    print("\n--- Predicted Epigenetic Ages ---")
    print(predicted_ages)

except Exception as e:
    print(f"An error occurred during prediction: {e}")