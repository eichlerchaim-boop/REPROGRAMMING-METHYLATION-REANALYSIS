from itertools import product

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from biolearn.model_gallery import ModelGallery

# ==========================================
# 1. שליפת המשקלים מהשעון (סריקה חכמה ובטוחה)
# ==========================================
print("Loading Skin & Blood clock weights...")
gallery = ModelGallery()
clock = gallery.get("Horvathv2", imputation_method="none")

weights_series = None

# סורקים את כל התוכן של אובייקט השעון כדי למצוא איפה המשקלים מתחבאים
for attr_name in dir(clock):
    try:
        attr_val = getattr(clock, attr_name)

        # אם זו סדרה (Series) של פנדס
        if isinstance(attr_val, pd.Series) and len(attr_val) > 50:
            if str(attr_val.index[0]).startswith('cg') or str(attr_val.index[1]).startswith('cg'):
                weights_series = attr_val
                break

        # אם זו טבלה (DataFrame) של פנדס
        elif isinstance(attr_val, pd.DataFrame) and len(attr_val) > 50:
            if str(attr_val.index[0]).startswith('cg') or str(attr_val.index[1]).startswith('cg'):
                # לוקחים רק את העמודה הראשונה כדי שזה יהיה וקטור חד-ממדי
                weights_series = attr_val.iloc[:, 0]
                break

        # אם זה מילון (Dictionary)
        elif isinstance(attr_val, dict) and len(attr_val) > 50:
            keys = list(attr_val.keys())
            if str(keys[0]).startswith('cg') or str(keys[1]).startswith('cg'):
                weights_series = pd.Series(attr_val)
                break
    except:
        continue

if weights_series is None:
    raise ValueError("Could not find the weights inside the clock object. The library structure is completely hidden.")

# המרת האינדקס לטקסט וסינון רק לפרובים של מתילציה (מחיקת Intercept)
weights_series.index = weights_series.index.astype(str)
weights = weights_series[weights_series.index.str.startswith('cg')].dropna()
print(f"Extracted {len(weights)} precise weights from the clock.")

# ==========================================
# 2. טעינת הנתונים שלך (GSE142439)
# ==========================================
print("Loading local experimental data...")
local_betas = pd.read_csv("GSE142439_beta_values.csv", index_col=0)
local_meta = pd.read_csv("GSE142439_full_metadata_clean.csv").set_index('Sample_geo_accession')

# התאמת הפרובים בין הדאטה לשעון (השלמת חסרים בממוצע למקרה שצריך)
common_cpgs = local_betas.index.intersection(weights.index)
betas = local_betas.loc[common_cpgs].fillna(local_betas.loc[common_cpgs].mean(axis=1))

# יצירת וקטור המשקלים המסודר
W = weights.loc[common_cpgs].values

# נרמול וקטור המשקלים של השעון לווקטור יחידה (Unit Vector)
# כדי שהחישוב הגיאומטרי יהיה מדויק לחלוטין
W_hat = W / np.linalg.norm(W)

# ==========================================
# 3. ניתוח וקטורי - הטלה אורתוגונלית (הצערה מול קלקול)
# ==========================================
print("Calculating Rejuvenation vs Dysregulation vectors...")
results = []
delta_vectors = []  # שומרים את ה-Delta_X הגולמי של כל אדם, דרוש למבחן הפרמוטציה בהמשך

for ind in local_meta['individual'].unique():
    # מציאת הדגימות של אותו אדם
    norm_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Normal')].index
    treat_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Treated')].index

    if len(norm_idx) == 1 and len(treat_idx) == 1:
        # שליפת ערכי המתילציה של הזוג כווקטורים של מספרים
        X_norm = betas[norm_idx[0]].values
        X_treat = betas[treat_idx[0]].values

        # התנועה הכוללת שיצר הטיפול במרחב האפיגנטי (Delta)
        Delta_X = X_treat - X_norm
        delta_vectors.append(Delta_X)

        # 1. תנועה על ציר ההזדקנות (Projection)
        # מכפלה סקלרית של התנועה עם וקטור השעון
        movement_on_aging_axis = np.dot(Delta_X, W_hat)

        # 2. התנועה האורתוגונלית (הקלקול נטו)
        # מחסרים מהתנועה הכוללת את מה שקרה על ציר ההזדקנות, ונשארים רק עם הרעש
        dysregulation_vector = Delta_X - (movement_on_aging_axis * W_hat)

        # גודל העיוות (אורך הוקטור)
        dysregulation_magnitude = np.linalg.norm(dysregulation_vector)

        results.append({
            'Individual': ind,
            'Aging_Axis_Movement': movement_on_aging_axis,
            'Dysregulation_Magnitude': dysregulation_magnitude
        })

res_df = pd.DataFrame(results)
Delta_all = np.array(delta_vectors)  # shape: (n_individuals, n_clock_cpgs)

# ==========================================
# 4. ציור הגרף (וקטורים של קלקול מול הצערה)
# ==========================================
plt.figure(figsize=(10, 8))

# תא נורמלי במרכז
plt.scatter([0], [0], c='blue', s=200, label='Normal Cell (Reference = 0,0)', zorder=5)

# הוספת חצים לתאים המטופלים
for i, row in res_df.iterrows():
    plt.arrow(
        0, 0,
        row['Aging_Axis_Movement'], row['Dysregulation_Magnitude'],
        color='red', alpha=0.6, width=0.005, head_width=0.03,
        length_includes_head=True
    )
    plt.scatter(
        row['Aging_Axis_Movement'], row['Dysregulation_Magnitude'],
        c='red', s=100, marker='*', zorder=5
    )
    plt.text(
        row['Aging_Axis_Movement'], row['Dysregulation_Magnitude'] + 0.05,
        f"Ind {row['Individual']}", fontsize=9, ha='center'
    )

# צירי ייחוס
plt.axvline(0, color='gray', linestyle='--', alpha=0.5)
plt.axhline(0, color='gray', linestyle='--', alpha=0.5)

plt.title('True Rejuvenation vs. Epigenetic Dysregulation\n(Orthogonal Vector Analysis)', fontsize=14)
plt.xlabel('Movement along Clock Axis (Negative = Rejuvenation, Positive = Aging)', fontsize=12)
plt.ylabel('Dysregulation Magnitude (Orthogonal Noise)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
output_img = "Vector_Dysregulation_Analysis.png"
plt.savefig(output_img, dpi=300)
print(f"Saved analytical plot as '{output_img}'")

# הדפסת הסטטיסטיקה לקונסולה
print("\n--- Summary of Vector Movement ---")
print(res_df.to_string(index=False))

avg_rejuv = np.abs(res_df['Aging_Axis_Movement']).mean()
avg_dysreg = res_df['Dysregulation_Magnitude'].mean()
observed_ratio = avg_dysreg / avg_rejuv

print(f"\nAverage absolute movement along aging axis: {avg_rejuv:.4f}")
print(f"Average dysregulation (noise) magnitude:      {avg_dysreg:.4f}")
print(f"Ratio (Noise to Signal):                      {observed_ratio:.2f}x")

# ==========================================
# 5. מבחן מובהקות (Permutation Test) ליחס רעש/אות
# ==========================================
# שאלה: האם ציר ה-Horvath האמיתי "מתואם" עם השינוי שנמדד (Delta_X)
# הרבה יותר טוב מציר אקראי כלשהו באותו מרחב? אם לא - היחס הגבוה
# שראינו הוא תוצר של הגיאומטריה של מרחב רב-ממדי (וקטור אקראי תמיד
# מטיל השלכה קטנה על ציר קבוע ורכיב אורתוגונלי גדול), ולא עדות
# לדיסרגולציה ביולוגית ספציפית.
#
# למה לא shuffle של Normal/Treated? כי היפוך גלובלי של סימן Delta_X
# הופך את סימן ההיטל אבל לא משנה את הגדלים (norm) של ההיטל או של
# הרכיב האורתוגונלי - זה לא היה מזיז בכלל את היחס הנבדק.
# לכן מערבבים את שיוך המשקלים ל-CpGs: זה שומר על אותה התפלגות
# משקלים ואותה ממדיות, אבל מנתק את הציר מהזהות הביולוגית האמיתית.

def noise_to_signal_ratio(w_vector, delta_matrix):
    w_hat_local = w_vector / np.linalg.norm(w_vector)
    projections = delta_matrix @ w_hat_local  # (n_individuals,)
    orthogonal = delta_matrix - np.outer(projections, w_hat_local)
    signal = np.abs(projections).mean()
    noise = np.linalg.norm(orthogonal, axis=1).mean()
    return noise / signal

n_permutations = 10000
rng = np.random.default_rng(42)
null_ratios = np.empty(n_permutations)

w_shuffled = W.copy()
for i in range(n_permutations):
    rng.shuffle(w_shuffled)  # מערבב מי-מקבל-איזה-משקל, לא את ערכי המשקלים עצמם
    null_ratios[i] = noise_to_signal_ratio(w_shuffled, Delta_all)

# p-value חד-צדדי: כמה מהצירים האקראיים השיגו יחס נמוך (=מתואם) לפחות כמו האמיתי
p_value = (np.sum(null_ratios <= observed_ratio) + 1) / (n_permutations + 1)

print("\n--- Permutation Test: Is the real Horvath axis special? ---")
print(f"Observed noise/signal ratio (real clock axis):   {observed_ratio:.2f}x")
print(f"Null distribution (random axes) mean +/- std:    {null_ratios.mean():.2f}x +/- {null_ratios.std():.2f}x")
print(f"Null distribution range (min - max):             {null_ratios.min():.2f}x - {null_ratios.max():.2f}x")
print(f"P-value (real axis ratio <= random axis ratio):  {p_value:.4f}  (n={n_permutations} permutations)")

if p_value < 0.05:
    print("=> The real clock axis aligns with the treatment effect SIGNIFICANTLY better than chance.")
    print("   (There IS a coordinated aging-axis signal, even though noise dominates in absolute terms.)")
else:
    print("=> The real clock axis does NOT align better than a random axis of the same dimensionality.")
    print("   (The high noise/signal ratio may simply reflect high-dimensional geometry, not")
    print("    evidence of treatment-specific dysregulation.)")

# היסטוגרמת ההתפלגות האפסית מול הערך שנמדד בפועל
plt.figure(figsize=(9, 6))
plt.hist(null_ratios, bins=60, color='lightgray', edgecolor='gray', label=f'Null distribution\n({n_permutations} random axes)')
plt.axvline(observed_ratio, color='red', linewidth=2, label=f'Observed ratio (real clock) = {observed_ratio:.2f}x')
plt.title(f'Permutation Test: Noise/Signal Ratio\nReal Clock Axis vs. Random Axes (p={p_value:.4f})', fontsize=13)
plt.xlabel('Noise-to-Signal Ratio')
plt.ylabel('Count (out of permutations)')
plt.legend()
plt.tight_layout()
plt.savefig("Permutation_Test_NoiseSignal.png", dpi=300)
print("\nSaved permutation test plot as 'Permutation_Test_NoiseSignal.png'")

# ==========================================
# 6. תיקונים לפי ביקורת: פרצנטיל מפורש, פירוט ברמת-תורם, sign-flip מדויק,
#    ומדד-אפקט יציב (cosine similarity) שלא "מתפוצץ" כשה-signal קרוב לאפס
# ==========================================
# ערכי p גבוהים כמו 0.91 לא אומרים "יש הוכחה לרעש" - הם אומרים איפה
# הסטטיסטיקה הנצפית ממוקמת בהתפלגות האפס. מדווחים כאן גם את הפרצנטיל
# באופן מפורש, כדי שהמשמעות תהיה חד-משמעית: לא "לא-מובהק" סתמי, אלא
# "הציר האמיתי מיושר פחות טוב מ-X% מהצירים האקראיים".
percentile_worse_than = 100 * np.mean(null_ratios <= observed_ratio)
print(f"\nExplicit percentile: the real clock axis is WORSE aligned (higher noise/signal) "
      f"than {percentile_worse_than:.1f}% of random axes.")
print("Lower noise/signal ratio = stronger alignment with the real clock axis.")

print("\n--- Per-donor breakdown (unit of replication = donor, n=8) ---")
print(res_df.to_string(index=False))
n_donors = len(res_df)
obs_signed = res_df['Aging_Axis_Movement'].to_numpy(float)
n_toward_rejuv = int((obs_signed < 0).sum())
print(f"\nDonors moving toward rejuvenation (negative projection on clock axis): "
      f"{n_toward_rejuv}/{n_donors}")

# מבחן sign-flip מדויק (לא פרמוטציה על משקלים - החלפת סימן על ההיטל
# הנצפה של כל תורם, בכל 2^8 הקומבינציות האפשריות) על ההיטל הממוצע החתום
signs = np.array(list(product([-1.0, 1.0], repeat=n_donors)))
perm_means = (signs * obs_signed).mean(axis=1)
obs_mean_signed = obs_signed.mean()
p_signflip = float(np.mean(np.abs(perm_means) >= abs(obs_mean_signed) - 1e-12))
print(f"Exact two-sided donor sign-flip P-value on mean signed projection "
      f"({2**n_donors} sign patterns): {p_signflip:.4f}")

# מדד-אפקט יציב: cosine similarity לכל תורם = ההיטל חלקי אורך וקטור-השינוי
# הכולל של אותו תורם. חסום ב-[-1, 1], לא מתפוצץ כשה-signal קרוב לאפס
# (בניגוד ליחס רעש/אות, שמתפוצץ כשה-signal->0).
cos_per_donor = res_df['Aging_Axis_Movement'] / np.sqrt(
    res_df['Aging_Axis_Movement'] ** 2 + res_df['Dysregulation_Magnitude'] ** 2
)
print(f"\nPer-donor cosine similarity to clock axis (bounded [-1,1], stable near-zero signal):")
for ind, c in zip(res_df['Individual'], cos_per_donor):
    print(f"  Individual {ind}: cosine similarity = {c:.4f}")
observed_abs_cos = float(cos_per_donor.abs().mean())
print(f"Mean |cosine similarity| across donors: {observed_abs_cos:.4f}")


def mean_abs_cosine(w_vector, delta_matrix):
    w_hat_local = w_vector / np.linalg.norm(w_vector)
    proj = delta_matrix @ w_hat_local
    norms = np.linalg.norm(delta_matrix, axis=1)
    return float(np.mean(np.abs(proj / norms)))


null_cos = np.empty(n_permutations)
w_shuffled_cos = W.copy()
for i in range(n_permutations):
    rng.shuffle(w_shuffled_cos)
    null_cos[i] = mean_abs_cosine(w_shuffled_cos, Delta_all)
# חד-צדדי: cosine similarity גבוה יותר = יישור טוב יותר (כיוון הפוך מהיחס)
p_cos = float((np.sum(null_cos >= observed_abs_cos) + 1) / (n_permutations + 1))
percentile_cos = 100 * np.mean(null_cos <= observed_abs_cos)
print(f"\nPermutation test on cosine-similarity statistic:")
print(f"Null distribution (random axes) mean +/- std: {null_cos.mean():.4f} +/- {null_cos.std():.4f}")
print(f"P-value (real >= random, one-sided toward alignment): {p_cos:.4f}")
print(f"Percentile of real axis in null distribution: {percentile_cos:.1f}%")

plt.figure(figsize=(9, 6))
plt.hist(null_cos, bins=60, color='lightgray', edgecolor='gray',
         label=f'Null distribution\n({n_permutations} random axes)')
plt.axvline(observed_abs_cos, color='red', linewidth=2,
            label=f'Observed |cosine similarity| = {observed_abs_cos:.4f}')
plt.title(f'Permutation Test: Mean |Cosine Similarity| to Clock Axis\n'
          f'(bounded, stable effect size; p={p_cos:.4f})', fontsize=13)
plt.xlabel('Mean |cosine similarity| across donors')
plt.ylabel('Count (out of permutations)')
plt.legend()
plt.tight_layout()
plt.savefig("Permutation_Test_CosineSimilarity.png", dpi=300)
print("\nSaved cosine-similarity permutation test plot as 'Permutation_Test_CosineSimilarity.png'")