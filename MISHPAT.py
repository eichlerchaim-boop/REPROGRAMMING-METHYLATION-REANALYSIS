import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from biolearn.model_gallery import ModelGallery
from biolearn.data_library import DataLibrary

# ==========================================
# 1. חילוץ "בכוח" של אתרי השעון מהמודל
# ==========================================
print("Loading Skin & Blood clock from biolearn...")
gallery = ModelGallery()
clock = gallery.get("Horvathv2", imputation_method="none")

clock_cpgs = []

for attr_name in dir(clock):
    try:
        attr_val = getattr(clock, attr_name)
        if isinstance(attr_val, (pd.Series, pd.DataFrame)) and len(attr_val) > 50:
            sample = str(attr_val.index[0])
            if sample.startswith('cg'):
                clock_cpgs = attr_val.index.tolist()
                break
        elif isinstance(attr_val, (list, tuple, np.ndarray)) and len(attr_val) > 50:
            sample = str(list(attr_val)[0])
            if sample.startswith('cg'):
                clock_cpgs = list(attr_val)
                break
        elif isinstance(attr_val, dict) and len(attr_val) > 50:
            sample = str(list(attr_val.keys())[0])
            if sample.startswith('cg'):
                clock_cpgs = list(attr_val.keys())
                break
    except:
        continue

clock_cpgs = [str(cpg) for cpg in clock_cpgs if str(cpg).startswith('cg')]

if not clock_cpgs:
    raise ValueError("Could not extract CpGs from the model.")

print(f"Successfully extracted {len(clock_cpgs)} specific clock CpGs!")

# ==========================================
# 2. טעינת דאטה הרפרנס (GSE40279: גילאי 19-101)
# ==========================================
print("Downloading/Loading Reference Dataset GSE40279 (this may take a few minutes)...")
ref_source = DataLibrary().get("GSE40279")

# פקודת load מושכת את הנתונים בפועל
if hasattr(ref_source, 'load'):
    ref_dataset = ref_source.load()
else:
    ref_dataset = ref_source

# קריאה לטבלאות דרך המאפיינים הנכונים של biolearn
ref_betas = ref_dataset.dnam
ref_meta = ref_dataset.metadata

# סינון הרפרנס רק לאתרי השעון שחילצנו
common_cpgs = ref_betas.index.intersection(clock_cpgs)
ref_betas_clock = ref_betas.loc[common_cpgs]

print(f"Using {len(common_cpgs)} clock CpGs found in the reference data.")

# ==========================================
# 3. טעינת הדאטה המקומי (הניסוי שלך GSE142439)
# ==========================================
print("Loading local experimental data...")
local_betas = pd.read_csv("GSE142439_beta_values.csv", index_col=0)
local_meta = pd.read_csv("GSE142439_full_metadata_clean.csv").set_index('Sample_geo_accession')

local_betas_clock = local_betas.loc[common_cpgs]

# ==========================================
# 4. בניית ציר ההזדקנות והטלת הניסוי לתוכו
# ==========================================
print("Fitting PCA on Natural Aging Reference...")
pca = PCA(n_components=2)
X_ref = ref_betas_clock.T

# ניקוי NaN אם יש (קורה לפעמים ב-GEO) והחלפה בממוצע של הפרוב
X_ref = X_ref.fillna(X_ref.mean())

pca.fit(X_ref)

ref_pca = pd.DataFrame(pca.transform(X_ref), columns=['PC1', 'PC2'], index=X_ref.index)

# מציאת עמודת הגיל אצל האנשים הנורמליים
age_col = [c for c in ref_meta.columns if 'age' in c.lower()][0]
ref_pca['Age'] = pd.to_numeric(ref_meta[age_col], errors='coerce')

print("Projecting experimental cells into the natural aging space...")
X_local = local_betas_clock.T
X_local = X_local.fillna(X_local.mean())

local_pca = pd.DataFrame(pca.transform(X_local), columns=['PC1', 'PC2'], index=X_local.index)
local_pca['Age'] = pd.to_numeric(local_meta['age'], errors='coerce')
local_pca['Status'] = local_meta['treatmentstatus']

# ==========================================
# 5. ציור הגרף המשולב להוכחת ההשערה
# ==========================================
plt.figure(figsize=(12, 8))

# שכבת הבסיס
scatter = plt.scatter(
    ref_pca['PC1'], ref_pca['PC2'],
    c=ref_pca['Age'], cmap='Greys', alpha=0.4, s=30, label='Natural Aging Trajectory (GSE40279)'
)
plt.colorbar(scatter, label='Chronological Age (19-101)')

# שכבת הניסוי
normal_pts = local_pca[local_pca['Status'] == 'Normal']
treated_pts = local_pca[local_pca['Status'] == 'Treated']

plt.scatter(normal_pts['PC1'], normal_pts['PC2'], c='blue', s=150, edgecolors='white', label='Your Cells: Normal')
plt.scatter(treated_pts['PC1'], treated_pts['PC2'], c='red', s=200, marker='*', edgecolors='black', label='Your Cells: Treated')

# מתיחת קווים
for ind in local_meta['individual'].unique():
    person_samples = local_meta[local_meta['individual'] == ind].index
    person_pca = local_pca.loc[local_pca.index.intersection(person_samples)]
    if len(person_pca) == 2:
        plt.plot(person_pca['PC1'], person_pca['PC2'], color='red', linestyle='-', alpha=0.5, linewidth=2)

plt.title('Rejuvenation vs. Dysregulation:\nProjecting Reprogrammed Cells onto Natural Aging Space', fontsize=14)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
plt.legend()
plt.tight_layout()

output_img = "Aging_Trajectory_Projection.png"
plt.savefig(output_img, dpi=300)
print(f"Saved final analytical plot as '{output_img}'")

# ==========================================
# 6. מבחן מובהקות (Permutation Test) - האם התזוזה Normal->Treated
#    מתואמת עם כיוון ההזדקנות הטבעי (PC1,PC2 -> Age) יותר מהמקרה?
# ==========================================
# אותו רעיון כמו ב-NOIU.py, מותאם למרחב המצומצם (PC1,PC2):
# במקום לערבב שיוך משקלי CpG, מערבבים את תוויות הגיל הכרונולוגי
# בקוהורט הרפרנס הטבעי. זה בונה "כיווני הזדקנות" אקראיים באותו מישור
# PCA (ללא רה-פיטינג של ה-PCA עצמו, רק של הרגרסיה שמגדירה את הכיוון),
# ובודק אם הכיוון האמיתי (מבוסס גיל אמיתי) מתואם עם השינוי הניסיוני
# טוב יותר מכיוונים אקראיים.
print("\nRunning permutation test on PCA aging-direction alignment...")

ref_pca_valid = ref_pca.dropna(subset=['Age'])
X_ref_pc = ref_pca_valid[['PC1', 'PC2']].values

reg = LinearRegression().fit(X_ref_pc, ref_pca_valid['Age'])
b_hat = np.array([reg.coef_[0], reg.coef_[1]])
b_hat = b_hat / np.linalg.norm(b_hat)

# תיקון לפי ביקורת: (1) לדווח כמה מהגיל מוסבר ע"י PC1+PC2 בפועל - PCA
# מחפש שונות כוללת, לא גיל, ואין הבטחה שאות-הגיל ריכוזי דווקא בשני
# הרכיבים הראשונים. (2) להימנע מהשם "true aging direction" - זהו כיוון
# שנאמד מתוך קוהורט דם (GSE40279), בעוד הטיפול נעשה על פיברובלסטים ותאי
# אנדותל. אין הצדקה לכנות אותו "אמיתי" עבור הרקמות האלה - זו הכללה בין
# רקמות שלא נבדקה.
r2_age_explained = reg.score(X_ref_pc, ref_pca_valid['Age'])
print(f"\n[Caveat] Variance in chronological age explained by PC1+PC2 in the "
      f"GSE40279 reference: R^2 = {r2_age_explained:.4f}")
print("[Caveat] GSE40279 is a WHOLE-BLOOD cohort; the treated cells here are skin")
print("         fibroblasts and vein endothelial cells. The direction below is an")
print("         'age-associated direction estimated from the blood reference cohort',")
print("         NOT a validated 'true aging direction' for these cell types.")

# תזוזת Delta_PC (Treated - Normal) לכל אדם עם זוג תקין
delta_pcs = []
for ind in local_meta['individual'].unique():
    norm_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Normal')].index
    treat_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Treated')].index
    if len(norm_idx) == 1 and len(treat_idx) == 1:
        p_norm = local_pca.loc[norm_idx[0], ['PC1', 'PC2']].values.astype(float)
        p_treat = local_pca.loc[treat_idx[0], ['PC1', 'PC2']].values.astype(float)
        delta_pcs.append(p_treat - p_norm)
Delta_PC_all = np.array(delta_pcs)  # shape: (n_individuals, 2)


def noise_to_signal_ratio_2d(direction, delta_matrix):
    d_hat = direction / np.linalg.norm(direction)
    projections = delta_matrix @ d_hat
    orthogonal = delta_matrix - np.outer(projections, d_hat)
    signal = np.abs(projections).mean()
    noise = np.linalg.norm(orthogonal, axis=1).mean()
    return noise / signal


observed_ratio_pca = noise_to_signal_ratio_2d(b_hat, Delta_PC_all)

n_permutations = 10000
rng = np.random.default_rng(42)
null_ratios_pca = np.empty(n_permutations)
ages_shuffled = ref_pca_valid['Age'].values.copy()

for i in range(n_permutations):
    rng.shuffle(ages_shuffled)  # מערבב מי-מקבל-איזה-גיל, לא את ערכי הגיל עצמם
    reg_perm = LinearRegression().fit(X_ref_pc, ages_shuffled)
    b_perm = np.array([reg_perm.coef_[0], reg_perm.coef_[1]])
    null_ratios_pca[i] = noise_to_signal_ratio_2d(b_perm, Delta_PC_all)

p_value_pca = (np.sum(null_ratios_pca <= observed_ratio_pca) + 1) / (n_permutations + 1)

percentile_pca = 100 * np.mean(null_ratios_pca <= observed_ratio_pca)
print("\n--- Permutation Test: Is the blood-cohort age-associated PCA direction special? ---")
print(f"R^2(Age ~ PC1,PC2) in GSE40279 reference: {r2_age_explained:.4f}")
print(f"Observed noise/signal ratio (age-associated PC1,PC2 direction, blood cohort): {observed_ratio_pca:.2f}x")
print(f"Null distribution (random age-labels) mean +/- std:        {null_ratios_pca.mean():.2f}x +/- {null_ratios_pca.std():.2f}x")
print(f"Null distribution range (min - max):                        {null_ratios_pca.min():.2f}x - {null_ratios_pca.max():.2f}x")
print(f"P-value (real direction ratio <= random direction ratio):   {p_value_pca:.4f}  (n={n_permutations} permutations)")
print(f"Explicit percentile: worse-aligned than {percentile_pca:.1f}% of random directions.")

if p_value_pca < 0.05:
    print("=> The Normal->Treated shift aligns with this blood-cohort age-associated direction SIGNIFICANTLY better than chance.")
else:
    print("=> The Normal->Treated shift does NOT align with this blood-cohort age-associated direction better than a random direction.")
    print("   (No statistical evidence of coordinated movement toward/away from this direction. Because GSE40279 is blood")
    print("    and the treated cells are fibroblasts/endothelial cells, this result does not establish - and does not rule")
    print("    out - alignment with a hypothetical tissue-matched aging direction, which was not available for this test.)")

plt.figure(figsize=(9, 6))
plt.hist(null_ratios_pca, bins=60, color='lightgray', edgecolor='gray',
         label=f'Null distribution\n({n_permutations} shuffled age-labels)')
plt.axvline(observed_ratio_pca, color='red', linewidth=2,
            label=f'Observed ratio (age-associated PC1,PC2 direction) = {observed_ratio_pca:.2f}x')
plt.title(f'Permutation Test: Noise/Signal Ratio in PCA Space\n'
          f'Blood-Cohort Age-Associated Direction vs. Random Directions (p={p_value_pca:.4f}, R2={r2_age_explained:.2f})',
          fontsize=13)
plt.xlabel('Noise-to-Signal Ratio (PCA space)')
plt.ylabel('Count (out of permutations)')
plt.legend()
plt.tight_layout()
plt.savefig("Permutation_Test_PCA_NoiseSignal.png", dpi=300)
print("\nSaved PCA permutation test plot as 'Permutation_Test_PCA_NoiseSignal.png'")