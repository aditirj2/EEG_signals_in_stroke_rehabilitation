"""
NE412 EEG Feature Extraction Pipeline
=======================================
Steps:
  1. Swap channels for left-hemisphere lesion stroke subjects
  2. Extract PSD features (low beta: 13-20 Hz, high beta: 20-30 Hz) via Welch
  3. Extract Functional Connectivity via Pearson correlation (envelope)
  4. Extract Phase Coherence via imaginary part of Coherency (iCoh)

Output: one CSV per task condition (20per, 40per) with all features per subject.

Usage:
    python feature_extraction.py --data_root /path/to/data --output_dir ./features
"""

import os
import argparse
import numpy as np
import pandas as pd
import mne
from mne_connectivity import spectral_connectivity_epochs
from scipy.signal import welch, hilbert
from scipy.stats import pearsonr
from itertools import combinations
import warnings
warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────

# Subjects whose lesion is LEFT hemisphere → swap channels
LEFT_LESION_SUBJECTS = {"S02", "S03", "S05", "S07", "S08", "S12", "S14", "S15"}

# EMG channels to exclude
EMG_CHANNELS = ["Deltoid", "Biceps", "Triceps", "Majors"]

# Frequency bands
FREQ_BANDS = {
    "low_beta":  (13, 20),
    "high_beta": (20, 30),
}

# Symmetric left-right channel pairs for hemisphere swapping (10-20 system)
CHANNEL_SWAP_PAIRS = [
    ("Fp1", "Fp2"),
    ("F7",  "F8"),
    ("F3",  "F4"),
    ("F1",  "F2"),
    ("F5",  "F6"),
    ("FC5", "FC6"),
    ("FC3", "FC4"),
    ("FC1", "FC2"),
    ("FT7", "FT8"),
    ("C5",  "C6"),
    ("C3",  "C4"),
    ("C1",  "C2"),
    ("T7",  "T8"),
    ("CP5", "CP6"),
    ("CP3", "CP4"),
    ("CP1", "CP2"),
    ("TP7", "TP8"),
    ("P7",  "P8"),
    ("P5",  "P6"),
    ("P3",  "P4"),
    ("P1",  "P2"),
    ("PO7", "PO8"),
    ("PO3", "PO4"),
    ("O1",  "O2"),
    ("AF7", "AF8"),
    ("AF3", "AF4"),
]

TASK_CONDITIONS = ["20per", "40per"]


# ─────────────────────────────────────────────────────────────
# STEP 1: CHANNEL SWAPPING
# ─────────────────────────────────────────────────────────────

def swap_hemispheres(epochs: mne.Epochs) -> mne.Epochs:
    """
    Mirror left↔right hemisphere channels so that all subjects'
    affected side appears on the right hemisphere.
    Only swaps channels that exist in the data.
    """
    data = epochs.get_data().copy()          # (n_epochs, n_channels, n_times)
    ch_names = epochs.ch_names
    ch_idx = {ch: i for i, ch in enumerate(ch_names)}

    for left_ch, right_ch in CHANNEL_SWAP_PAIRS:
        if left_ch in ch_idx and right_ch in ch_idx:
            l, r = ch_idx[left_ch], ch_idx[right_ch]
            data[:, l, :], data[:, r, :] = data[:, r, :].copy(), data[:, l, :].copy()

    # Build new Epochs object with swapped data
    info = epochs.info.copy()
    swapped = mne.EpochsArray(data, info, tmin=epochs.tmin, verbose=False)
    return swapped


# ─────────────────────────────────────────────────────────────
# STEP 2: PSD FEATURES (Welch, low & high beta)
# ─────────────────────────────────────────────────────────────

def compute_psd_features(epochs: mne.Epochs, eeg_picks: list) -> dict:
    """
    Compute mean band power per channel per beta sub-band using Welch's method.
    Returns a flat dict: {band_channel: mean_power, ...}
    Averaged across all epochs for a subject.
    """
    data = epochs.get_data(picks=eeg_picks)  # (n_epochs, n_ch, n_times)
    sfreq = epochs.info["sfreq"]
    ch_names = [epochs.ch_names[i] for i in eeg_picks]

    features = {}
    for band_name, (fmin, fmax) in FREQ_BANDS.items():
        # Welch PSD for all epochs and channels
        # data shape: (n_epochs, n_ch, n_times)
        # we average PSD over epochs → shape: (n_ch, n_freqs)
        band_powers = []
        for epoch in data:
            # epoch: (n_ch, n_times)
            freqs, psd = welch(epoch, fs=sfreq, nperseg=int(sfreq))  # 1-sec window
            freq_mask = (freqs >= fmin) & (freqs <= fmax)
            bp = psd[:, freq_mask].mean(axis=1)  # mean power in band, per channel
            band_powers.append(bp)

        band_powers = np.array(band_powers)  # (n_epochs, n_ch)
        mean_bp = band_powers.mean(axis=0)   # average over epochs → (n_ch,)

        for ch, val in zip(ch_names, mean_bp):
            features[f"psd_{band_name}_{ch}"] = val

    return features


# ─────────────────────────────────────────────────────────────
# STEP 3: FUNCTIONAL CONNECTIVITY (Pearson correlation of envelopes)
# ─────────────────────────────────────────────────────────────

def compute_fc_pearson(epochs: mne.Epochs, eeg_picks: list) -> dict:
    """
    Functional connectivity via Pearson correlation of analytic envelopes
    (amplitude envelope correlation, AEC).
    Computed in the full beta band (13–30 Hz), averaged over epochs.
    Returns upper-triangle channel pairs: {fc_pearson_CH1_CH2: mean_r}
    """
    data = epochs.get_data(picks=eeg_picks)  # (n_epochs, n_ch, n_times)
    ch_names = [epochs.ch_names[i] for i in eeg_picks]
    sfreq = epochs.info["sfreq"]

    # Band-pass filter to full beta band before envelope
    data_filt = mne.filter.filter_data(
        data.reshape(-1, data.shape[-1]),   # treat each epoch×channel as a signal
        sfreq=sfreq, l_freq=13, h_freq=30,
        method="fir", verbose=False
    ).reshape(data.shape)

    n_epochs, n_ch, _ = data_filt.shape
    pair_corrs = {}

    for e in range(n_epochs):
        # Compute analytic envelope via Hilbert transform
        envelopes = np.abs(hilbert(data_filt[e], axis=-1))  # (n_ch, n_times)

        for (i, ch_i), (j, ch_j) in combinations(enumerate(ch_names), 2):
            r, _ = pearsonr(envelopes[i], envelopes[j])
            key = f"fc_pearson_{ch_i}_{ch_j}"
            pair_corrs.setdefault(key, []).append(r)

    # Average correlation over epochs
    features = {k: np.mean(v) for k, v in pair_corrs.items()}
    return features


# ─────────────────────────────────────────────────────────────
# STEP 4: PHASE COHERENCE (imaginary Coherency, iCoh)
# ─────────────────────────────────────────────────────────────

def compute_icoh(epochs: mne.Epochs, eeg_picks: list) -> dict:
    """
    Phase coherence via imaginary part of Coherency (iCoh) using
    mne-connectivity's spectral_connectivity_epochs.
    Computed in low beta and high beta bands.
    Returns {icoh_band_CH1_CH2: mean_value}
    """
    # mne-connectivity needs the full epochs object with correct picks
    epochs_eeg = epochs.copy().pick(eeg_picks)
    ch_names = epochs_eeg.ch_names
    sfreq = epochs_eeg.info["sfreq"]

    features = {}

    for band_name, (fmin, fmax) in FREQ_BANDS.items():
        con = spectral_connectivity_epochs(
            epochs_eeg,
            method="cohy",          # complex coherency; imag part = iCoh
            mode="multitaper",
            sfreq=sfreq,
            fmin=fmin,
            fmax=fmax,
            faverage=True,          # average over freq within band
            verbose=False,
        )

        # con.get_data() shape: (n_connections, n_freqs=1) after faverage
        con_data = np.imag(con.get_data()).squeeze()  # (n_connections,)

        # Reconstruct channel pair names from connectivity indices
        n_ch = len(ch_names)
        idx = 0
        for i in range(n_ch):
            for j in range(i + 1, n_ch):
                key = f"icoh_{band_name}_{ch_names[i]}_{ch_names[j]}"
                features[key] = con_data[idx]
                idx += 1

    return features


# ─────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────

def find_fif_file(subject_dir: str, task: str) -> str | None:
    """
    Walk the subject directory and find the .fif file for the given task.
    Expected structure: subject_dir / <task_folder> / *-epo.fif
    """
    for root, dirs, files in os.walk(subject_dir):
        for f in files:
            if task in root and f.endswith(".fif"):
                return os.path.join(root, f)
    return None


def process_subject(subject_id: str, subject_dir: str, task: str) -> dict | None:
    """
    Load epochs, optionally swap channels, extract all features.
    Returns a flat feature dict for one subject × task.
    """
    fif_path = find_fif_file(subject_dir, task)
    if fif_path is None:
        print(f"  [SKIP] {subject_id} / {task}: no .fif file found")
        return None

    print(f"  Loading {subject_id} / {task}: {fif_path}")
    epochs = mne.read_epochs(fif_path, preload=True, verbose=False)

    # Drop EMG channels
    existing_emg = [c for c in EMG_CHANNELS if c in epochs.ch_names]
    if existing_emg:
        epochs.drop_channels(existing_emg)

    # Step 1: Swap hemispheres for left-lesion subjects
    if subject_id in LEFT_LESION_SUBJECTS:
        print(f"    → Swapping hemispheres for {subject_id} (left lesion)")
        epochs = swap_hemispheres(epochs)

    # EEG picks (all remaining channels are EEG after EMG drop)
    eeg_picks = list(range(len(epochs.ch_names)))

    # Step 2: PSD features
    print(f"    → Computing PSD features...")
    psd_feats = compute_psd_features(epochs, eeg_picks)

    # Step 3: Functional connectivity (Pearson AEC)
    print(f"    → Computing functional connectivity (Pearson AEC)...")
    fc_feats = compute_fc_pearson(epochs, eeg_picks)

    # Step 4: Phase coherence (iCoh)
    print(f"    → Computing phase coherence (iCoh)...")
    icoh_feats = compute_icoh(epochs, eeg_picks)

    # Combine
    row = {"subject_id": subject_id, "task": task}
    row.update(psd_feats)
    row.update(fc_feats)
    row.update(icoh_feats)

    return row


def run_pipeline(data_root: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    all_rows = []

    # Discover subjects: any folder starting with C or S + digits
    subject_dirs = sorted([
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d))
        and (d.startswith("C") or d.startswith("S"))
    ])

    print(f"Found {len(subject_dirs)} subject folders: {subject_dirs}\n")

    for subj in subject_dirs:
        subj_path = os.path.join(data_root, subj)
        for task in TASK_CONDITIONS:
            row = process_subject(subj, subj_path, task)
            if row is not None:
                all_rows.append(row)

    if not all_rows:
        print("No data found. Check --data_root path and folder structure.")
        return

    df = pd.DataFrame(all_rows)

    # Save combined CSV
    combined_path = os.path.join(output_dir, "all_features.csv")
    df.to_csv(combined_path, index=False)
    print(f"\n✓ Saved combined features: {combined_path}")
    print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    # Also save per-task CSVs
    for task in TASK_CONDITIONS:
        task_df = df[df["task"] == task]
        task_path = os.path.join(output_dir, f"features_{task}.csv")
        task_df.to_csv(task_path, index=False)
        print(f"  Saved {task} features: {task_path}  ({len(task_df)} subjects)")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NE412 EEG Feature Extraction")
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Root directory containing subject folders (e.g., /data/eeg_dataset)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./features",
        help="Directory to save output CSVs (default: ./features)"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("NE412 EEG Feature Extraction Pipeline")
    print("=" * 60)
    run_pipeline(args.data_root, args.output_dir)
