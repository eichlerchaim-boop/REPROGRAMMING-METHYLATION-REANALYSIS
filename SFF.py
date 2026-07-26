import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from biolearn.model_gallery import ModelGallery

# ==========================================
# 1. שליפת המשקלים וחלוקה ל-2 קבוצות
# ==========================================
print("Loading clock weights...")
gallery = ModelGallery()
clock = gallery.get("Horvathv2", imputation_method="none")

weights_series = None
for attr_name in dir(clock):
    try:
        attr_val = getattr(clock, attr_name)
        if isinstance(attr_val, pd.Series) and len(attr_val) > 50:
            if str(attr_val.index[0]).startswith('cg'): weights_series = attr_val; break
        elif isinstance(attr_val, pd.DataFrame) and len(attr_val) > 50:
            if str(attr_val.index[0]).startswith('cg'): weights_series = attr_val.iloc[:, 0]; break
        elif isinstance(attr_val, dict) and len(attr_val) > 50:
            if str(list(attr_val.keys())[0]).startswith('cg'): weights_series = pd.Series(attr_val); break
    except:
        continue

weights_series.index = weights_series.index.astype(str)
weights = weights_series[weights_series.index.str.startswith('cg')].dropna()

# החיתוך הקריטי לפי ההשערה שלך:
pos_weights = weights[weights > 0]  # אתרים שעולים עם הגיל
neg_weights = weights[weights < 0]  # אתרים שיורדים עם הגיל

print(f"Total clock CpGs: {len(weights)}")
print(f"CpGs that gain methylation with age (Positive): {len(pos_weights)}")
print(f"CpGs that lose methylation with age (Negative): {len(neg_weights)}")

# ==========================================
# 2. קריאת הנתונים וחישוב השינוי נטו (Delta)
# ==========================================
local_betas = pd.read_csv("GSE142439_beta_values.csv", index_col=0)
local_meta = pd.read_csv("GSE142439_full_metadata_clean.csv").set_index('Sample_geo_accession')

common_cpgs = local_betas.index.intersection(weights.index)
betas = local_betas.loc[common_cpgs].fillna(local_betas.loc[common_cpgs].mean(axis=1))

results = []

for ind in local_meta['individual'].unique():
    norm_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Normal')].index
    treat_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Treated')].index

    if len(norm_idx) == 1 and len(treat_idx) == 1:
        # ההבדל במתילציה (אחרי פחות לפני). מינוס = דה-מתילציה, פלוס = רה-מתילציה
        delta = betas[treat_idx[0]] - betas[norm_idx[0]]

        # ממוצע השינוי במתילציה בכל קבוצה
        delta_pos = delta.loc[delta.index.intersection(pos_weights.index)].mean()
        delta_neg = delta.loc[delta.index.intersection(neg_weights.index)].mean()

        results.append({
            'Individual': ind,
            'Delta_in_Positive_Sites': delta_pos,
            'Delta_in_Negative_Sites': delta_neg
        })

df_res = pd.DataFrame(results)

# ==========================================
# 3. הדפסה וציור להמחשת ההרס
# ==========================================
print("\n--- Average Methylation Change (Delta) per Individual ---")
print(df_res.to_string(index=False))

avg_pos_change = df_res['Delta_in_Positive_Sites'].mean()
avg_neg_change = df_res['Delta_in_Negative_Sites'].mean()

print(f"\nAverage change in sites that NEED to go down (Positive weights): {avg_pos_change:.4f}")
print(f"Average change in sites that NEED to go up (Negative weights):  {avg_neg_change:.4f}")

# ציור התוצאות
plt.figure(figsize=(9, 6))
bar_width = 0.35
index = np.arange(len(df_res))

plt.bar(index, df_res['Delta_in_Positive_Sites'], bar_width, color='skyblue',
        label='Sites that normally GAIN methylation with age')
plt.bar(index + bar_width, df_res['Delta_in_Negative_Sites'], bar_width, color='salmon',
        label='Sites that normally LOSE methylation with age')

plt.axhline(0, color='black', linewidth=1)
plt.xlabel('Individual', fontsize=12)
plt.ylabel('Average Change in Methylation (Beta Value Delta)', fontsize=12)
plt.title('Is it Rejuvenation or Just Erasure?\nTesting the Global Demethylation Hypothesis', fontsize=14)
plt.xticks(index + bar_width / 2, df_res['Individual'])
plt.legend()
plt.tight_layout()
plt.savefig("Demethylation_Hypothesis.png", dpi=300)
print("\nSaved plot as 'Demethylation_Hypothesis.png'")

# ==========================================
# 4. מבחן מובהקות (Permutation Test) - האם החלוקה האמיתית
#    (Positive/Negative לפי סימן משקל Horvath) מסבירה חוסר-סימטריה
#    בין הקבוצות יותר מחלוקה אקראית של אותם גדלים?
# ==========================================
# תחת "הצערה אמיתית": אתרים עם משקל שלילי (Neg) אמורים לעלות
# (delta_neg > 0) בעוד אתרים עם משקל חיובי (Pos) אמורים לרדת
# (delta_pos < 0) - ולכן ההפרש delta_neg - delta_pos אמור להיות גדול
# וחיובי. תחת "מחיקה גורפת ולא-ספציפית": שני הסוגים יורדים יחד, וההפרש
# הזה לא אמור להיות שונה מהפרש שמתקבל מחלוקה אקראית לגמרי לשתי קבוצות
# באותם גדלים (ללא קשר לסימן המשקל האמיתי של כל CpG).
print("\nRunning permutation test on positive/negative site asymmetry...")

delta_matrix = []
for ind in local_meta['individual'].unique():
    norm_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Normal')].index
    treat_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Treated')].index
    if len(norm_idx) == 1 and len(treat_idx) == 1:
        delta_matrix.append((betas[treat_idx[0]] - betas[norm_idx[0]]).values)
delta_matrix = np.array(delta_matrix)  # shape: (n_individuals, n_common_cpgs)

pos_mask_true = betas.index.isin(pos_weights.index)


def asymmetry_stat(pos_mask, deltas):
    pos_per_ind = deltas[:, pos_mask].mean(axis=1)
    neg_per_ind = deltas[:, ~pos_mask].mean(axis=1)
    return neg_per_ind.mean() - pos_per_ind.mean()


observed_diff = asymmetry_stat(pos_mask_true, delta_matrix)

n_permutations = 10000
rng = np.random.default_rng(42)
null_diffs = np.empty(n_permutations)
mask_shuffled = pos_mask_true.copy()

for i in range(n_permutations):
    rng.shuffle(mask_shuffled)  # שומר על אותם n_pos, n_neg בדיוק, מערבב רק את הזהות
    null_diffs[i] = asymmetry_stat(mask_shuffled, delta_matrix)

# מבחן דו-צדדי: האם |ההפרש האמיתי| קיצוני יותר מ-|הפרש אקראי|?
p_value = (np.sum(np.abs(null_diffs) >= np.abs(observed_diff)) + 1) / (n_permutations + 1)

print("\n--- Permutation Test: Is the Positive/Negative weight-sign split special? ---")
print(f"Observed asymmetry (Avg_Delta_Negative - Avg_Delta_Positive):  {observed_diff:.5f}")
print(f"Null distribution (random splits) mean +/- std:                {null_diffs.mean():.5f} +/- {null_diffs.std():.5f}")
print(f"Null distribution range (min - max):                            {null_diffs.min():.5f} - {null_diffs.max():.5f}")
print(f"P-value (|real diff| <= |random diff|, two-sided):              {p_value:.4f}  (n={n_permutations} permutations)")

if p_value < 0.05:
    print("=> The real Positive/Negative weight-sign split shows SIGNIFICANTLY more asymmetry than a random split.")
    print("   (There IS a direction-specific effect tied to true clock CpG identity.)")
else:
    print("=> The real Positive/Negative split is NOT more asymmetric than a random split of the same sizes.")
    print("   (Consistent with non-specific, global demethylation/erasure rather than direction-specific reversal.)")

plt.figure(figsize=(9, 6))
plt.hist(null_diffs, bins=60, color='lightgray', edgecolor='gray',
         label=f'Null distribution\n({n_permutations} random splits)')
plt.axvline(observed_diff, color='red', linewidth=2, label=f'Observed asymmetry (real split) = {observed_diff:.5f}')
plt.title(f'Permutation Test: Positive/Negative Site Asymmetry\nReal Weight-Sign Split vs. Random Splits (p={p_value:.4f})',
          fontsize=13)
plt.xlabel('Asymmetry (Avg Delta Negative-weight sites - Avg Delta Positive-weight sites)')
plt.ylabel('Count (out of permutations)')
plt.legend()
plt.tight_layout()
plt.savefig("Permutation_Test_Demethylation.png", dpi=300)
print("\nSaved permutation test plot as 'Permutation_Test_Demethylation.png'")