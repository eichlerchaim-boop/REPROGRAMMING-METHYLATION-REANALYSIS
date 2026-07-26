"""Robustness check requested by reviewers: repeat the axis-alignment test (NOIU.py)
and the site-sign-asymmetry test (SFF.py) using a SECOND, independent clock
(Horvath pan-tissue, Horvathv1, 353 CpGs) in addition to the skin & blood clock
(Horvathv2, 391 CpGs) already tested. This checks whether the null result is specific
to one clock's CpG set, or holds generally across different published clock structures.
"""
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from biolearn.model_gallery import ModelGallery

N_PERMUTATIONS = 10000
SEED = 42


def get_horvath_weights(model_name):
    gallery = ModelGallery()
    clock = gallery.get(model_name, imputation_method="none")
    weights_series = None
    for attr_name in dir(clock):
        try:
            attr_val = getattr(clock, attr_name)
            if isinstance(attr_val, pd.Series) and len(attr_val) > 50:
                if str(attr_val.index[0]).startswith('cg'):
                    weights_series = attr_val
                    break
            elif isinstance(attr_val, pd.DataFrame) and len(attr_val) > 50:
                if str(attr_val.index[0]).startswith('cg'):
                    weights_series = attr_val.iloc[:, 0]
                    break
            elif isinstance(attr_val, dict) and len(attr_val) > 50:
                if str(list(attr_val.keys())[0]).startswith('cg'):
                    weights_series = pd.Series(attr_val)
                    break
        except Exception:
            continue
    if weights_series is None:
        raise ValueError(f"Could not extract CpG weights from {model_name}.")
    weights_series.index = weights_series.index.astype(str)
    weights = weights_series[weights_series.index.str.startswith('cg')].dropna()
    return weights


def noise_to_signal_ratio(w_vector, delta_matrix):
    w_hat = w_vector / np.linalg.norm(w_vector)
    projections = delta_matrix @ w_hat
    orthogonal = delta_matrix - np.outer(projections, w_hat)
    signal = np.abs(projections).mean()
    noise = np.linalg.norm(orthogonal, axis=1).mean()
    return noise / signal, projections


def axis_alignment_test(weights, delta_matrix, rng):
    obs_ratio, obs_proj = noise_to_signal_ratio(weights, delta_matrix)
    w_shuffled = weights.copy()
    null_ratios = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        rng.shuffle(w_shuffled)
        null_ratios[i], _ = noise_to_signal_ratio(w_shuffled, delta_matrix)
    p_ratio = (np.sum(null_ratios <= obs_ratio) + 1) / (N_PERMUTATIONS + 1)

    n_donors = len(obs_proj)
    signs = np.array(list(product([-1.0, 1.0], repeat=n_donors)))
    perm_means = (signs * obs_proj).mean(axis=1)
    p_signflip = np.mean(np.abs(perm_means) >= abs(obs_proj.mean()) - 1e-12)
    return obs_ratio, null_ratios, p_ratio, obs_proj, p_signflip


def asymmetry_stat(pos_mask, deltas):
    pos_per_ind = deltas[:, pos_mask].mean(axis=1)
    neg_per_ind = deltas[:, ~pos_mask].mean(axis=1)
    return neg_per_ind.mean() - pos_per_ind.mean()


def site_asymmetry_test(betas_common, pos_mask_true, individuals, local_meta, rng):
    delta_matrix = []
    for ind in individuals:
        norm_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Normal')].index
        treat_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Treated')].index
        if len(norm_idx) == 1 and len(treat_idx) == 1:
            delta_matrix.append((betas_common[treat_idx[0]] - betas_common[norm_idx[0]]).values)
    delta_matrix = np.array(delta_matrix)

    observed_diff = asymmetry_stat(pos_mask_true, delta_matrix)
    mask_shuffled = pos_mask_true.copy()
    null_diffs = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        rng.shuffle(mask_shuffled)
        null_diffs[i] = asymmetry_stat(mask_shuffled, delta_matrix)
    p_value = (np.sum(np.abs(null_diffs) >= np.abs(observed_diff)) + 1) / (N_PERMUTATIONS + 1)
    return observed_diff, null_diffs, p_value


def run_clock(model_name, label, local_betas, local_meta):
    print(f"\n{'=' * 70}\nCLOCK: {label} ({model_name})\n{'=' * 70}")
    weights = get_horvath_weights(model_name)
    pos_weights = weights[weights > 0]
    neg_weights = weights[weights < 0]
    print(f"Total CpGs: {len(weights)} (positive={len(pos_weights)}, negative={len(neg_weights)})")

    common_cpgs = local_betas.index.intersection(weights.index)
    betas = local_betas.loc[common_cpgs].fillna(local_betas.loc[common_cpgs].mean(axis=1))
    W = weights.loc[common_cpgs].values
    print(f"Common CpGs with GSE142439 array: {len(common_cpgs)} / {len(weights)}")

    individuals = local_meta['individual'].unique()
    delta_vectors = []
    for ind in individuals:
        norm_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Normal')].index
        treat_idx = local_meta[(local_meta['individual'] == ind) & (local_meta['treatmentstatus'] == 'Treated')].index
        if len(norm_idx) == 1 and len(treat_idx) == 1:
            delta_vectors.append((betas[treat_idx[0]] - betas[norm_idx[0]]).values)
    Delta_all = np.array(delta_vectors)

    rng1 = np.random.default_rng(SEED)
    obs_ratio, null_ratios, p_ratio, obs_proj, p_signflip = axis_alignment_test(W, Delta_all, rng1)
    print(f"\n--- Axis-alignment test (like NOIU.py) ---")
    print(f"Noise/signal ratio: {obs_ratio:.2f}x (null {null_ratios.mean():.2f}x +/- {null_ratios.std():.2f}x), "
          f"p={p_ratio:.4f}")
    print(f"Donor-level exact sign-flip on mean projection: p={p_signflip:.4f} "
          f"({(obs_proj < 0).sum()}/{len(obs_proj)} donors toward rejuvenation)")

    rng2 = np.random.default_rng(SEED)
    pos_mask_true = betas.index.isin(pos_weights.index)
    obs_diff, null_diffs, p_asym = site_asymmetry_test(betas, pos_mask_true, individuals, local_meta, rng2)
    print(f"\n--- Site-sign asymmetry test (like SFF.py) ---")
    print(f"Observed asymmetry: {obs_diff:.5f} (null {null_diffs.mean():.5f} +/- {null_diffs.std():.5f}), "
          f"p={p_asym:.4f}")

    return {
        "clock": label, "n_cpgs": len(common_cpgs),
        "axis_ratio": obs_ratio, "axis_p": p_ratio, "axis_signflip_p": p_signflip,
        "asymmetry": obs_diff, "asymmetry_p": p_asym,
    }, null_ratios, obs_ratio, null_diffs, obs_diff


def main():
    local_betas = pd.read_csv("GSE142439_beta_values.csv", index_col=0)
    local_meta = pd.read_csv("GSE142439_full_metadata_clean.csv").set_index('Sample_geo_accession')

    results = []
    plot_data = {}
    for model_name, label in [("Horvathv2", "Skin_Blood_391"), ("Horvathv1", "Pan_Tissue_353")]:
        res, null_ratios, obs_ratio, null_diffs, obs_diff = run_clock(model_name, label, local_betas, local_meta)
        results.append(res)
        plot_data[label] = (null_ratios, obs_ratio, null_diffs, obs_diff)

    res_df = pd.DataFrame(results)
    res_df.to_csv("robustness_second_clock_summary.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for col, (label, (null_ratios, obs_ratio, null_diffs, obs_diff)) in enumerate(plot_data.items()):
        axes[0, col].hist(null_ratios, bins=50, color='lightgray', edgecolor='gray')
        axes[0, col].axvline(obs_ratio, color='red', linewidth=2)
        axes[0, col].set_title(f'{label}: axis-alignment ratio')
        axes[0, col].set_xlabel('Noise-to-signal ratio')

        axes[1, col].hist(null_diffs, bins=50, color='lightgray', edgecolor='gray')
        axes[1, col].axvline(obs_diff, color='red', linewidth=2)
        axes[1, col].set_title(f'{label}: site-sign asymmetry')
        axes[1, col].set_xlabel('Asymmetry (Delta_neg - Delta_pos)')
    plt.tight_layout()
    plt.savefig("Robustness_Second_Clock.png", dpi=200)

    print("\n" + "=" * 70)
    print("SECOND-CLOCK ROBUSTNESS SUMMARY")
    print("=" * 70)
    print(res_df.to_string(index=False))
    print("\nSaved: robustness_second_clock_summary.csv, Robustness_Second_Clock.png")


if __name__ == "__main__":
    main()
