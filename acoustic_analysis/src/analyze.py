#!/usr/bin/env python3
"""Extract full-recording VSPY features and align phone intervals at 1 ms."""
import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

# Each worker handles a recording, so limit nested numerical parallelism.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from parselmouth import Data, Sound, praat
from scipy.stats import binom
import soundfile as sf
from vspy import vspy
from vspy.align.textgrid import label_frames

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "acoustic_analysis"
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".aif", ".aiff", ".ogg"}
RECORDING_GROUPS = {
    "timbre_reference": "timbre_reference",
    "style_reference": "accent_reference",
    "openvoice_output": "openvoice",
    "seed_vc_output": "seedvc",
}
REFERENCE_GROUPS = ["timbre_reference", "accent_reference"]
# The acoustic groups pool the four perceptual classifications by timbre match.
TRANSFER_GROUPS = {
    "voice_transfer": "Voice transfer",
    "no_voice_transfer": "No voice transfer",
}
CLASSIFICATION_GROUPS = {
    "both": "voice_transfer",
    "timbre_only": "voice_transfer",
    "neither": "no_voice_transfer",
    "accent_only": "no_voice_transfer",
}


def relative(path):
    return path.relative_to(ROOT).as_posix()


def discover():
    audio = []
    grids = defaultdict(list)
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = [
            name for name in subdirectories
            if not name.startswith(".") and Path(directory, name) != ANALYSIS
        ]
        for name in files:
            path = Path(directory, name)
            suffix = path.suffix.lower()
            if suffix in AUDIO_SUFFIXES:
                audio.append(path)
            elif suffix == ".textgrid":
                grids[path.stem.casefold()].append(path)
    return sorted(audio), grids


def find_grid(audio, grids):
    candidates = grids[audio.stem.casefold()]
    directories = [audio.parent, audio.parent.with_name(audio.parent.name + "_textgrids")]
    if audio.parent.name == "all_files_normalized":
        directories.append(audio.parent.with_name("all_files"))
    for directory in directories:
        for grid in candidates:
            if grid.parent == directory:
                return grid

    if audio.parent.name == "all_files_normalized":
        match = re.fullmatch(
            r"(?:(seed_vc|openvoice)_(top5|bottom5)_)?"
            r"(source|reference|output)_(sentence[12])_(.+)", audio.stem
        )
        if match:
            model, rank, role, sentence, stem = match.groups()
            corpus = audio.parent.parent
            if model:
                direct = corpus / model / rank / role / sentence / (stem + ".TextGrid")
                if direct.is_file():
                    return direct
            candidates = [
                grid for grid in grids[stem.casefold()]
                if grid.parent.name == sentence and grid.parent.parent.name == role
            ]

    if not candidates:
        return None
    # A fallback must share the recording's timeline and have matching
    # phone intervals across any copies of the annotation.
    duration = sf.info(audio).duration
    matches = [
        grid for grid in sorted(candidates)
        if abs(praat.call(Data.read(str(grid)), "Get end time") - duration) <= 0.01
    ]
    if matches and all(phone_intervals(grid) == phone_intervals(matches[0]) for grid in matches[1:]):
        return matches[0]
    return None


def phone_intervals(grid, name="phones"):
    data = Data.read(str(grid))
    call = praat.call
    for tier in range(1, call(data, "Get number of tiers") + 1):
        if call(data, "Get tier name", tier) == name and call(data, "Is interval tier", tier):
            return [
                (1000 * call(data, "Get start time of interval", tier, i),
                 1000 * call(data, "Get end time of interval", tier, i),
                 call(data, "Get label of interval", tier, i))
                for i in range(1, call(data, "Get number of intervals", tier) + 1)
            ]
    raise ValueError(f"No {name} interval tier in {grid}")


def extract_group(jobs, refresh_labels):
    """Extract once for byte-identical audio, then label each path separately."""
    base = None
    rows = []
    with TemporaryDirectory() as scratch:
        for audio, grid, output in jobs:
            row = {"audio": relative(audio), "textgrid": relative(grid) if grid else "",
                   "output": relative(output), "frames": 0, "phone_frames": 0, "error": ""}
            try:
                if not refresh_labels and output.exists() and output.stat().st_mtime_ns >= max(
                    path.stat().st_mtime_ns for path in (audio, grid, Path(__file__)) if path
                ):
                    frames = pd.read_csv(output, usecols=["t_ms", "phones"])
                else:
                    if refresh_labels and output.exists() and output.stat().st_mtime_ns >= audio.stat().st_mtime_ns:
                        frames = pd.read_csv(output, low_memory=False, float_precision="round_trip").drop(columns="phones")
                    else:
                        if base is None:
                            extracted = vspy(audio, Path(scratch) / "features.csv", frameshift_ms=1)
                            if extracted.empty or not np.array_equal(
                                extracted["t_ms"], np.arange(len(extracted))
                            ):
                                raise ValueError("VSPY did not return a contiguous 1 ms time grid")
                            base = extracted
                        frames = base.assign(filename=audio.name)
                    intervals = phone_intervals(grid) if grid else []

                    frames["phones"] = label_frames(
                        [interval for interval in intervals if interval[2]], len(frames)
                    )
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with NamedTemporaryFile(dir=output.parent, suffix=".tmp.gz", delete=False) as handle:
                        temporary = Path(handle.name)
                    try:
                        frames.to_csv(temporary, index=False)
                        temporary.replace(output)
                    finally:
                        temporary.unlink(missing_ok=True)
                row["frames"] = len(frames)
                row["phone_frames"] = int(frames["phones"].notna().sum())
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def recording_group(path):
    parts = Path(path).parts
    if len(parts) >= 3 and parts[0] == "source_audio":
        return RECORDING_GROUPS.get(parts[1])
    return None


def concatenate_features(inventory):
    """Write the four source-audio groups into one frame-level CSV."""
    inputs = [
        (label, row)
        for row in inventory.itertuples(index=False)
        if (label := recording_group(row.audio))
    ]
    if not inputs:
        return False
    missing_groups = set(RECORDING_GROUPS.values()) - {label for label, _ in inputs}
    failures = [row.audio for _, row in inputs if row.error]
    if missing_groups or failures:
        print(f"Combined CSV pending. Missing groups: {sorted(missing_groups)}. "
              f"Failed recordings: {failures}", flush=True)
        return False

    destination = ANALYSIS / "results" / "vspy_features.csv"
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            for index, (label, row) in enumerate(inputs):
                with pd.read_csv(
                    ROOT / row.output, chunksize=20_000,
                    low_memory=False, float_precision="round_trip",
                    dtype={"phones": "string", "p0_id": "string"},
                    keep_default_na=False, na_values=[""],
                ) as reader:
                    for chunk_index, frames in enumerate(reader):
                        frames.insert(0, "textgrid", row.textgrid)
                        frames.insert(0, "audio", row.audio)
                        frames.insert(0, "group", label)
                        frames.to_csv(stream, index=False, header=index == 0 and chunk_index == 0)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {relative(destination)} with {sum(row.frames for _, row in inputs):,} frames "
          f"from {len(inputs)} recordings", flush=True)
    return True


VOWELS = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AH0": "ə", "AO": "ɔ",
    "AX": "ə", "EH": "ɛ", "IH": "ɪ", "IY": "i", "UH": "ʊ", "UW": "u",
    "UX": "ʉ",
}



EDGE_VOWELS = ("i", "u", "æ", "ɑ")
NORMALIZED_TIME = np.arange(10, 91)

TRAJECTORY_PLOT_R = """
suppressPackageStartupMessages(library(ggplot2))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], fileEncoding = "UTF-8")
d$vowel <- factor(d$vowel, levels = c("i", "u", "æ", "ɑ"))
palette <- c(timbre_reference = "#0072B2", accent_reference = "#D55E00",
             voice_transfer = "#009E73", no_voice_transfer = "#555555")

p <- ggplot(d, aes(time_percent, mean_z, color = group)) +
  geom_smooth(method = "loess", formula = y ~ x, span = 0.35,
              se = FALSE, n = 201, linewidth = 0.85) +
  facet_grid(formant ~ vowel, scales = "free_y",
             axes = "all", axis.labels = "all") +
  scale_color_manual(values = palette, breaks = names(palette),
                     labels = c("Timbre reference", "Accent reference",
                                "Voice transfer", "No voice transfer")) +
  scale_x_continuous(breaks = seq(10, 90, 20)) +
  labs(x = "Normalized vowel duration (%)", y = "Formant z-score (within gender)", color = NULL) +
  theme_bw(base_size = 11) +
  theme(legend.position = "bottom", strip.background = element_blank(),
        strip.text = element_text(face = "bold"),
        strip.text.x = element_text(size = 16), panel.grid = element_blank(),
        panel.spacing = grid::unit(1.1, "lines"))
ggsave(args[2], p, width = 11, height = 6, dpi = 300, bg = "white")
"""


def screen_formant_track(formants):
    """Flag invalid formant pairs and spikes relative to an 11 ms neighborhood."""
    screened = formants.astype(float, copy=True)
    if not len(screened):
        return screened
    ordered = np.isfinite(screened).all(axis=1) & (screened[:, 0] > 0)
    ordered &= screened[:, 1] > screened[:, 0]
    screened[~ordered] = np.nan
    # Pad with missing frames so edge windows use only measurements in the token.
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(screened, ((5, 5), (0, 0)), constant_values=np.nan), 11, axis=0
    )
    supported = np.isfinite(windows).sum(axis=2) >= 5
    for column, minimum_deviation in enumerate((100, 150)):
        eligible = supported[:, column] & ordered
        neighborhoods = windows[eligible, column]
        centers = np.nanmedian(neighborhoods, axis=1)
        mad = np.nanmedian(np.abs(neighborhoods - centers[:, None]), axis=1)
        deviations = np.abs(screened[eligible, column] - centers)
        rejected = deviations > np.maximum(minimum_deviation, 3 * 1.4826 * mad)
        screened[np.flatnonzero(eligible)[rejected], column] = np.nan
    return screened


def normalized_formants(frame_times, values, start, end):
    result = np.full((len(NORMALIZED_TIME), 2), np.nan)
    if len(frame_times) < 2:
        return result
    target_times = start + NORMALIZED_TIME * (end - start) / 100
    # Use the nearest in-token frame within 1 ms at either boundary.
    supported = (target_times >= frame_times[0] - 1) & (target_times <= frame_times[-1] + 1)
    for index in range(2):
        result[supported, index] = np.interp(
            target_times[supported], frame_times, values[:, index]
        )
    return result


def transfer_groups(tokens):
    """Use perceptual classifications for converted recordings and retain references."""
    classes = perceptual_voice_matches().set_index("output_file")["classification"]
    names = tokens["audio"].map(lambda audio: Path(audio).name)
    groups = names.map(classes).map(CLASSIFICATION_GROUPS)
    return groups.mask(tokens["group"].isin(REFERENCE_GROUPS), tokens["group"])


def perceptual_recordings(tokens):
    """Keep reference recordings and outputs classified by the listening experiments."""
    return tokens.loc[transfer_groups(tokens).notna()]


def assign_transfer_groups(tokens):
    groups = transfer_groups(tokens)
    return tokens.assign(group=groups).loc[groups.notna()]


def recording_genders(audio):
    metadata = pd.concat([
        pd.read_csv(ROOT / "source_metadata" / name, usecols=["mp3_file", "age_sex"])
        for name in ("accent_archive_metadata.csv", "english_source_speakers.csv")
    ])
    speakers = metadata["mp3_file"].map(lambda path: Path(path).stem)
    genders = metadata["age_sex"].str.rsplit(",", n=1).str[-1].str.strip().str.lower()
    # Use the voice reference for converted recordings. Both references have
    # the same recorded gender in the experiment.
    ids = audio.map(lambda path: Path(path).stem.removeprefix("timbre-").split("__source-")[0])
    assigned = ids.map(dict(zip(speakers, genders)))
    if not assigned.isin(["female", "male"]).all():
        raise ValueError(f"Missing gender metadata for {sorted(ids[~assigned.isin(['female', 'male'])].unique())}")
    return assigned


def gender_z_parameters(values, genders):
    grouped = values.groupby(genders)
    centers = grouped.mean()
    scales = grouped.std()
    if not np.isfinite(scales.to_numpy()).all() or scales.le(0).any().any():
        raise ValueError("Each gender needs a positive standard deviation for every acoustic feature")
    return centers, scales


def gender_z_scores(values, genders, strata=None):
    keys = genders if strata is None else [genders, strata]
    grouped = values.groupby(keys)
    scales = grouped.transform("std")
    if (values.notna() & (~np.isfinite(scales) | scales.le(0))).any().any():
        raise ValueError("Each gender needs a positive standard deviation for every acoustic feature")
    return (values - grouped.transform("mean")) / scales


def summarize_trajectories(tokens, contours):
    keys = ["group", "vowel", "formant", "time_percent"]
    curves = pd.concat([
        pd.DataFrame(contours[index], columns=["F1", "F2"])
        .assign(time_percent=NORMALIZED_TIME, group=row.group, vowel=row.vowel)
        .melt(id_vars=["group", "vowel", "time_percent"], var_name="formant", value_name="z")
        for index, row in tokens.iterrows()
    ], ignore_index=True)
    return curves.groupby(keys, as_index=False).agg(
        mean_z=("z", "mean"), n_tokens=("z", "count")
    )


def save_vowel_trajectories(trajectory):
    table = ANALYSIS / "results/vowel_trajectories.csv"
    figure = ANALYSIS / "figures/vowel_trajectories.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    trajectory.to_csv(table, index=False)
    subprocess.run(["Rscript", "--vanilla", "-", str(table), str(figure)],
                   input=TRAJECTORY_PLOT_R, text=True, check=True)



def measure_vowels(job):
    audio, grid, output = job
    if grid is None:
        raise ValueError(f"No TextGrid for {relative(audio)}")
    columns = ["t_ms", "F1_praat", "F2_praat"]
    if output.exists() and output.stat().st_mtime_ns >= audio.stat().st_mtime_ns:
        frames = pd.read_csv(output, usecols=columns)
    else:
        # Get the same Praat formants through VSPY while the full batch runs.
        with TemporaryDirectory() as scratch:
            frames = vspy(audio, Path(scratch) / "formants.csv", frameshift_ms=1,
                          features=["formants_praat"], f0_source="praat",
                          formant_source=None)[columns]
    times = frames["t_ms"].to_numpy()
    formants = frames[["F1_praat", "F2_praat"]].to_numpy()
    rows = []
    contours = []
    for start, end, label in phone_intervals(grid):
        match = re.match(r"^([A-Z]+)([0-9]?)(?=\s|_|$)", label.strip())
        if not match:
            continue
        phone, stress = match.groups()
        vowel = VOWELS.get(phone + stress, VOWELS.get(phone))
        if vowel is None:
            continue
        third = (end - start) / 3
        begin, stop = np.searchsorted(times, [start, end])
        token_times = times[begin:stop]
        token_formants = screen_formant_track(formants[begin:stop])
        middle = (token_times >= start + third) & (token_times < end - third)
        valid = token_formants[middle & np.isfinite(token_formants).all(axis=1)]
        if not len(valid):
            continue
        f1, f2 = valid.mean(axis=0)
        rows.append({"audio": relative(audio), "textgrid": relative(grid),
                     "group": recording_group(relative(audio)), "phone": label,
                     "vowel": vowel, "start_ms": start, "end_ms": end,
                     "middle_frames": len(valid), "F1": f1, "F2": f2})
        contours.append(normalized_formants(token_times, token_formants, start, end)
                        if vowel in EDGE_VOWELS else None)
    return rows, contours


def analyze_vowels(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows, contours = [], []
        for index, (batch, batch_contours) in enumerate(pool.map(measure_vowels, jobs), start=1):
            rows.extend(batch)
            contours.extend(batch_contours)
            if index % 25 == 0 or index == len(jobs):
                print(f"Measured vowels in {index}/{len(jobs)} recordings", flush=True)
    tokens = pd.DataFrame(rows)
    if tokens.empty or set(tokens["group"]) != set(RECORDING_GROUPS.values()):
        raise ValueError("Vowel measurements are required for all four recording groups")
    tokens = perceptual_recordings(tokens).copy()
    tokens["gender"] = recording_genders(tokens["audio"])
    formants = ["F1", "F2"]
    centers, scales = gender_z_parameters(tokens[formants], tokens["gender"])
    kept = screen_edge_vowels(tokens)
    normalized = assign_transfer_groups(tokens)
    normalized[["F1_z", "F2_z"]] = (
        (normalized[formants] - centers.loc[normalized["gender"]].to_numpy())
        / scales.loc[normalized["gender"]].to_numpy()
    )
    results = ANALYSIS / "results"
    results.mkdir(parents=True, exist_ok=True)
    for frame, token_file, mean_file in (
        (normalized, "vowel_tokens.csv", "vowel_means.csv"),
        (normalized.loc[kept.index], "edge_vowel_tokens.csv", "edge_vowel_means.csv"),
    ):
        means = frame.groupby(["group", "vowel"], as_index=False).agg(
            F1_z=("F1_z", "mean"), F2_z=("F2_z", "mean"), n_tokens=("F1_z", "size")
        )
        frame.to_csv(results / token_file, index=False)
        means.to_csv(results / mean_file, index=False)
    save_formant_voice_deltas(normalized)
    # Use the same gender-level parameters throughout the trajectory.
    for index, gender in kept["gender"].items():
        contours[index] = (contours[index] - centers.loc[gender].to_numpy()) / scales.loc[gender].to_numpy()
    save_vowel_trajectories(summarize_trajectories(assign_transfer_groups(kept), contours))


def screen_edge_vowels(tokens):
    edge = tokens.loc[tokens["vowel"].isin(EDGE_VOWELS)].copy()
    formants = ["F1", "F2"]
    group_keys = [edge["group"], edge["vowel"]]
    centers = edge.groupby(["group", "vowel"])[formants].transform("mean")
    errors = (edge[formants] - centers).abs()
    mae = errors.groupby(group_keys).transform("mean")
    thresholds = edge["group"].map({"accent_reference": 2}).fillna(3)
    kept = edge.loc[~errors.gt(mae.mul(thresholds, axis=0)).any(axis=1)]
    print(f"Saved {len(kept):,} edge-vowel tokens after removing "
          f"{len(edge) - len(kept):,} of {len(edge):,} tokens with MAE (k=2 for accent reference, k=3 otherwise)", flush=True)
    return kept


VOWEL_FEATURES = {
    "CPP": "CPP",
    "F3_praat": "F3",
    "F4_praat": "F4",
    "B1_praat": "B1",
    "B2_praat": "B2",
    "B3_praat": "B3",
    "B4_praat": "B4",
    "Energy": "Energy",
    "shr": "SHR",
    "SoE": "SoE",
    "HNR05": "HNR 0–500 Hz",
}
# VSPY's exported names already use the formant-corrected harmonics.
TILT_FEATURES = {
    "H1H2": "H1* − H2*",
    "H2H4": "H2* − H4*",
    "H2KH5K": "H2k* − H5k",
}
FRICATIVE_FEATURES = {
    "spectral_cog": "Center of gravity",
    "spectral_sdev": "Spectral SD",
    "spectral_skew": "Spectral skewness",
    "spectral_kurt": "Spectral excess kurtosis",
}
FRICATIVE_SYMBOLS = {
    "F": "f", "V": "v", "TH": "θ", "DH": "ð",
    "S": "s", "Z": "z", "SH": "ʃ", "ZH": "ʒ", "HH": "h",
}
FRICATIVE_PHONES = set(FRICATIVE_SYMBOLS)
VOICED_FRICATIVES = {"V", "DH", "Z", "ZH"}

ALL_VOWEL_PHONES = {phone.rstrip("012") for phone in VOWELS} | {
    "AW", "AY", "EY", "OW", "OY", "ER", "AXR", "IX",
}

def segment_feature_labels(segment):
    return {"fricative": FRICATIVE_FEATURES, "spectral_tilt": TILT_FEATURES,
            "vowel": VOWEL_FEATURES, "word_relative_energy": WORD_ENERGY_FEATURES,
            "vot": VOT_FEATURES}[segment]


FEATURE_BOX_PLOT_R = """
suppressPackageStartupMessages(library(ggplot2))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], fileEncoding = "UTF-8")
d$feature_label <- factor(d$feature_label, levels = unique(d$feature_label))
palette <- c("Voice transfer" = "#009E73", "No voice transfer" = "#555555")
d$group <- factor(d$group, levels = c("voice_transfer", "no_voice_transfer"),
                  labels = c("Voice transfer", "No voice transfer"))
n_features <- nlevels(d$feature_label)
four <- n_features == 4
by_sound <- length(args) == 4L
if (by_sound) {
  sounds <- read.csv(args[4], fileEncoding = "UTF-8")
  index <- match(d$phone, sounds$phone)
  d$sound <- factor(sounds$sound[index], levels = sounds$sound)
  d$voicing <- factor(sounds$voicing[index], levels = c("Voiced", "Voiceless"))
}
p <- ggplot(d, aes(group, absolute_delta, color = group, fill = group)) +
  geom_hline(yintercept = 0, linetype = "dashed", linewidth = 0.4, color = "grey45") +
  geom_boxplot(width = 0.5, alpha = 0.15,
               linewidth = 0.6, outlier.shape = NA) +
  geom_point(position = position_jitter(width = 0.10, height = 0, seed = 17),
             size = 1.45, alpha = 0.65, show.legend = FALSE) +
  scale_color_manual(values = palette, guide = "none") +
  scale_fill_manual(values = palette, guide = "none") +
  labs(x = "Perceptual group", y = args[3]) +
  theme_bw(base_size = 11) +
  theme(legend.position = "bottom", panel.grid.major.x = element_blank(),
        panel.grid.minor = element_blank(), strip.background = element_blank(),
        strip.text = element_text(face = "bold", size = 12))
if (by_sound) {
  p <- p + facet_grid(voicing + sound ~ feature_label, switch = "y") +
    theme(strip.placement = "outside", strip.background = element_rect(fill = "grey94"),
          strip.text.y.left = element_text(angle = 0),
          panel.spacing.y = grid::unit(0.4, "lines"))
  ggsave(args[2], p, width = 14, height = 2 + 1.35 * nlevels(droplevels(d$sound)),
         dpi = 300, bg = "white")
} else {
  p <- p + facet_wrap(vars(feature_label), ncol = if (four) 2 else min(3, n_features),
                      scales = "free_y", axes = "all")
  ggsave(args[2], p, width = if (n_features == 1) 4.8 else 10.5,
         height = if (four) 6.5 else if (n_features <= 3) 3.8 else 9.5,
         dpi = 300, bg = "white")
}
"""


def vowel_feature_frames(audio, cached_output):
    columns = ["t_ms", *VOWEL_FEATURES]
    if cached_output.exists() and cached_output.stat().st_mtime_ns >= audio.stat().st_mtime_ns:
        return pd.read_csv(cached_output, usecols=columns, float_precision="round_trip")[columns]

    # Match the full VSPY pipeline's resampling, alignment, and smoothing,
    # while running only the extractors needed for the requested columns.
    from vspy import registry
    from vspy.api import _resample, _smooth, get_cpp, get_energy, get_hnr, get_soe
    from vspy.io import read_wav

    samples, rate = _resample(*read_wav(audio))
    length = int(len(samples) / rate * 1000)
    with TemporaryDirectory() as scratch:
        wav = Path(scratch) / "resampled.wav"
        sf.write(wav, samples, rate, subtype="PCM_16")
        samples, rate = read_wav(wav)
        tracks = registry.run(["formants_praat", "shrp", "f0_straight"], wav, 1, length)

    f0 = tracks["f0_straight"]
    frames = tracks["formants_praat"]
    frames["shr"] = tracks["shrp"]["shr"]
    frames["CPP"] = get_cpp(samples, rate, f0, frame_shift=1)
    frames["Energy"] = get_energy(samples, rate, f0, frame_shift=1)
    frames["SoE"] = get_soe(samples, rate, f0, frameshift_ms=1)["soe"].to_numpy()
    frames["HNR05"] = get_hnr(samples, rate, f0, frameshift_ms=1)[0]
    return _smooth(frames)[columns]


def fricative_feature_frames(audio, cached_output):
    from vspy import registry
    from vspy.api import TARGET_FS, _resample
    from vspy.io import read_wav

    columns = ["t_ms", *FRICATIVE_FEATURES]
    info = sf.info(audio)
    common_rate = info.samplerate == TARGET_FS
    fresh = cached_output.exists() and cached_output.stat().st_mtime_ns >= audio.stat().st_mtime_ns
    if common_rate and fresh:
        return pd.read_csv(cached_output, usecols=columns, float_precision="round_trip")[columns]

    # Keep the same analysis bandwidth for outputs and references.
    if common_rate:
        length = int(info.frames / TARGET_FS * 1000)
        tracks = registry.run(["spectral_moments"], audio, 1, length)
    else:
        samples, rate = _resample(*read_wav(audio))
        length = int(len(samples) / rate * 1000)
        with TemporaryDirectory() as scratch:
            wav = Path(scratch) / "common_rate.wav"
            sf.write(wav, samples, rate, subtype="DOUBLE")
            tracks = registry.run(["spectral_moments"], wav, 1, length)
    return tracks["spectral_moments"].assign(t_ms=np.arange(length))[columns]


def spectral_tilt_frames(audio, cached_output, intervals):
    columns = ["t_ms", *TILT_FEATURES]
    if cached_output.exists() and cached_output.stat().st_mtime_ns >= audio.stat().st_mtime_ns:
        return pd.read_csv(cached_output, usecols=columns, float_precision="round_trip")[columns]

    from vspy import registry
    from vspy.api import SMOOTH_WIN, _resample, _smooth
    from vspy.features.get_2k5k import get_2k5k
    from vspy.features.get_harmonics import get_harmonics
    from vspy.features.spectral_tilts import compute_tilts
    from vspy.io import read_wav

    samples, rate = _resample(*read_wav(audio))
    length = int(len(samples) / rate * 1000)
    times = np.arange(length)
    with TemporaryDirectory() as scratch:
        wav = Path(scratch) / "resampled.wav"
        sf.write(wav, samples, rate, subtype="PCM_16")
        samples, rate = read_wav(wav)
        tracks = registry.run(["formants_praat", "f0_straight"], wav, 1, length)

    # Retain only middle-third frames and the preceding frames used by
    # VSPY's causal moving average. The pitch track still uses the full file.
    wanted = np.zeros(length, dtype=bool)
    for start, end, _ in intervals:
        first, stop = np.searchsorted(times, [start, end])
        if stop > first:
            wanted[max(0, first - SMOOTH_WIN + 1):stop] = True
    f0 = np.where(wanted, tracks["f0_straight"], np.nan)
    f1, f2, f3 = tracks["formants_praat"][["F1_praat", "F2_praat", "F3_praat"]].to_numpy().T
    h1, h2, h4 = get_harmonics(samples, rate, f0)
    h2k, f2k, h5k = get_2k5k(samples, rate, f0)
    unused = np.full(length, np.nan)
    tilts = compute_tilts(h1, h2, h4, unused, unused, unused, h2k, f2k, h5k,
                          f0, f1, f2, f3, rate)
    frames = pd.DataFrame({"t_ms": times, **{name: tilts[name] for name in TILT_FEATURES}})
    return _smooth(frames)[columns]


def middle_thirds(grid, phones):
    for start, end, label in phone_intervals(grid):
        match = re.match(r"^([A-Z]+)[0-9]?(?=\s|_|$)", label.strip())
        if match and match[1] in phones:
            width = (end - start) / 3
            yield start + width, end - width, match[1]


def measure_segment_features(job, segment):
    audio, grid, output = job
    if grid is None:
        raise ValueError(f"No TextGrid for {relative(audio)}")
    features = segment_feature_labels(segment)
    phones = FRICATIVE_PHONES if segment == "fricative" else ALL_VOWEL_PHONES
    intervals = list(middle_thirds(grid, phones))
    if segment == "fricative":
        frames = fricative_feature_frames(audio, output)
    elif segment == "spectral_tilt":
        frames = spectral_tilt_frames(audio, output, intervals)
    else:
        frames = vowel_feature_frames(audio, output)
    times = frames["t_ms"].to_numpy()
    values = frames[list(features)].to_numpy()
    rows = []
    for start, end, phone in intervals:
        begin, stop = np.searchsorted(times, [start, end])
        middle = values[begin:stop]
        finite = np.isfinite(middle)
        counts = finite.sum(axis=0)
        sums = np.where(finite, middle, 0).sum(axis=0)
        means = np.divide(sums, counts, out=np.full(len(features), np.nan), where=counts > 0)
        rows.append({"group": recording_group(relative(audio)), "audio": relative(audio),
                     "phone": phone, **dict(zip(features, means))})
    return rows


def fricative_alignment_jobs(jobs, workers, mfa_bin, dictionary, acoustic_model):
    """Use full-phone grids, or align recordings whose grids omit fricatives."""
    prepared, missing = [], []
    for audio, grid, output in jobs:
        if grid and any(phone.strip().split("_")[0] in FRICATIVE_PHONES
                        for _, _, phone in phone_intervals(grid)):
            prepared.append((audio, grid, output))
            continue
        aligned = ANALYSIS / "data/fricative_textgrids" / (audio.stem + ".TextGrid")
        prepared.append((audio, aligned, output))
        if not aligned.is_file() or aligned.stat().st_mtime_ns < audio.stat().st_mtime_ns:
            missing.append((audio, aligned))
    if not missing:
        return prepared

    executable = shutil.which(mfa_bin)
    if not executable:
        raise FileNotFoundError("Montreal Forced Aligner was not found. Set --mfa-bin.")
    transcript_script = ast.parse((ROOT / "helper_scripts/add_transcripts.py").read_text())
    transcript = next(ast.literal_eval(node.value) for node in transcript_script.body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "TRANSCRIPT"
                              for target in node.targets))
    print(f"Aligning {len(missing)} recordings with Montreal Forced Aligner", flush=True)
    with TemporaryDirectory(prefix="accent-fricatives-") as scratch:
        work = Path(scratch)
        corpus = work / "corpus"
        aligned_dir = work / "aligned"
        corpus.mkdir()
        from vspy.api import _resample
        from vspy.io import read_wav

        for audio, _ in missing:
            samples, rate = _resample(*read_wav(audio))
            sf.write(corpus / audio.name, samples, rate, subtype="PCM_16")
            (corpus / (audio.stem + ".lab")).write_text(transcript + "\n", encoding="utf-8")
        env = os.environ.copy()
        env.update(PATH=f"{Path(executable).parent}{os.pathsep}{env.get('PATH', '')}",
                   MFA_ROOT_DIR=str(work / "mfa"),
                   MPLCONFIGDIR=str(work / "matplotlib"),
                   NUMBA_CACHE_DIR=str(work / "numba"))
        try:
            subprocess.run([executable, "align", str(corpus), dictionary, acoustic_model,
                            str(aligned_dir), "--clean", "--single_speaker",
                            "--num_jobs", str(workers), "--beam", "100", "--retry_beam", "400"],
                           env=env, check=True)
        except subprocess.CalledProcessError:
            for log in sorted((work / "mfa").rglob("*.log")):
                errors = [line for line in log.read_text(errors="replace").splitlines()
                          if re.search(r"error|failed|fatal|denied", line, re.IGNORECASE)]
                if errors:
                    print(f"{log.name}: {errors[0]}", flush=True)
            raise
        unaligned = []
        for audio, aligned in missing:
            generated = aligned_dir / (audio.stem + ".TextGrid")
            if not generated.is_file() or not any(
                phone in FRICATIVE_PHONES for _, _, phone in phone_intervals(generated)
            ):
                unaligned.append(relative(audio))
                continue
            aligned.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(generated, aligned)
        if unaligned:
            raise ValueError("MFA yielded no fricative intervals for: " + ", ".join(unaligned))
    return prepared


def perceptual_analysis_jobs(jobs):
    voices = perceptual_voice_matches()
    names = set(voices.loc[voices["classification"].isin(CLASSIFICATION_GROUPS), "output_file"])
    return [
        job for job in jobs
        if recording_group(relative(job[0])) in REFERENCE_GROUPS
        or job[0].name in names
    ]


def analyze_segment_features(jobs, workers, segment, mfa_options=None):
    jobs = perceptual_analysis_jobs(jobs)
    if segment == "fricative":
        jobs = fricative_alignment_jobs(jobs, workers, *mfa_options)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(measure_segment_features, job, segment) for job in jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            if index % 25 == 0 or index == len(jobs):
                print(f"Measured {segment} features in {index}/{len(jobs)} recordings", flush=True)
    summarize_segment_features(rows, segment)


def phone_feature_outliers(tokens, features):
    keys = ["group", "phone"]
    centers = tokens.groupby(keys)[features].transform("mean")
    deviations = (tokens[features] - centers).abs()
    mae = deviations.groupby([tokens[key] for key in keys]).transform("mean")
    return deviations.gt(3 * mae)


def summarize_segment_features(rows, segment):
    labels = segment_feature_labels(segment)
    features = list(labels)
    # Screen outliers within each recording group (references and each model)
    # before relabelling outputs with their perceptual group.
    tokens = perceptual_recordings(pd.DataFrame(rows)).reset_index(drop=True)
    outliers = phone_feature_outliers(tokens, features)
    if segment == "fricative":
        analyze_fricatives_by_sound(tokens, outliers)
        return
    screened = tokens[["group", "audio", "phone"]].join(tokens[features].mask(outliers))
    genders = recording_genders(screened["audio"])
    screened[features] = gender_z_scores(screened[features], genders)
    screened = assign_transfer_groups(screened).reset_index(drop=True)
    summary = recording_feature_means(screened, labels, ["group", "audio"])
    expected_groups = len(REFERENCE_GROUPS) + len(TRANSFER_GROUPS)
    if len(summary.groupby(["feature", "group"], observed=True)) != expected_groups * len(features):
        raise ValueError("Each feature needs data from both references and both perceptual groups")
    table = ANALYSIS / "results" / f"{segment}_feature_recording_means.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(table, index=False)
    plot_feature_deltas(summary, segment)
    print(f"Computed {len(summary):,} recording–feature means from {len(tokens):,} {segment} tokens "
          f"after excluding {int(outliers.sum().sum()):,} token–feature outliers",
          flush=True)


def recording_feature_means(tokens, labels, keys):
    features = list(labels)
    by_recording = tokens.groupby(keys)[features]
    means = by_recording.mean().stack().rename("mean_value")
    counts = by_recording.count().stack().rename("n_tokens")
    summary = pd.concat([means, counts], axis=1, join="inner").rename_axis(
        [*keys, "feature"]
    ).reset_index()
    summary["feature_label"] = summary["feature"].map(labels)
    summary["feature"] = pd.Categorical(summary["feature"], categories=features, ordered=True)
    return summary.sort_values(["feature", *keys])


def voice_reference_deltas(summary, strata=()):
    voices = perceptual_voice_matches()[["output_file", "timbre"]]
    outputs = summary.loc[summary["group"].isin(TRANSFER_GROUPS)].copy()
    outputs["output_file"] = outputs["audio"].map(lambda path: Path(path).name)
    outputs = outputs.merge(voices, on="output_file", how="left", validate="many_to_one")
    if outputs["timbre"].isna().any():
        raise ValueError("Missing voice-reference mapping for a converted recording")
    lookup = summary.loc[summary["group"].eq("timbre_reference")].set_index(
        ["audio", "feature", *strata]
    )["mean_value"]
    outputs["reference"] = "voice_reference"
    outputs["reference_audio"] = "source_audio/timbre_reference/" + outputs["timbre"] + ".wav"
    reference_keys = pd.MultiIndex.from_frame(outputs[["reference_audio", "feature", *strata]])
    outputs["reference_mean"] = lookup.reindex(reference_keys).to_numpy()
    if not strata and outputs["reference_mean"].isna().any():
        raise ValueError("Missing matched voice-reference means")
    outputs = outputs.dropna(subset=["reference_mean"]).copy()
    outputs["delta"] = outputs["mean_value"] - outputs["reference_mean"]
    outputs["absolute_delta"] = outputs["delta"].abs()
    return outputs.sort_values([*strata, "feature", "group", "audio"])


def save_formant_voice_deltas(tokens):
    formants = tokens[["audio", "group", "vowel", "F1_z", "F2_z"]].rename(
        columns={"F1_z": "F1", "F2_z": "F2"}
    )
    means = recording_feature_means(formants, {"F1": "F1", "F2": "F2"},
                                    ["vowel", "group", "audio"])
    voice_reference_deltas(means, strata=("vowel",)).to_csv(
        ANALYSIS / "results/f1_f2_by_vowel_feature_deltas.csv", index=False
    )


def plot_feature_deltas(summary, segment):
    labels = segment_feature_labels(segment)
    table = ANALYSIS / "results" / f"{segment}_feature_deltas.csv"
    plot_data = voice_reference_deltas(summary)
    if plot_data.groupby(["feature", "group"], observed=True).ngroups != len(TRANSFER_GROUPS) * len(labels):
        raise ValueError(f"Expected voice-reference deltas for both groups per {segment} metric")
    plot_data["feature"] = pd.Categorical(plot_data["feature"], categories=labels, ordered=True)
    plot_data.sort_values(["feature", "group", "audio"]).to_csv(table, index=False)
    if segment == "vot":
        return
    figure_name = "word_relative_energy.png" if segment == "word_relative_energy" else f"{segment}_feature_boxplots.png"
    figure = ANALYSIS / "figures" / figure_name
    figure.parent.mkdir(parents=True, exist_ok=True)
    y_label = "Absolute difference from voice reference (within-gender SD)"
    subprocess.run(["Rscript", "--vanilla", "-", str(table), str(figure), y_label],
                   input=FEATURE_BOX_PLOT_R, text=True, check=True)


def analyze_fricatives_by_sound(tokens, outliers):
    features = list(FRICATIVE_FEATURES)
    screened = tokens[["group", "audio", "phone"]].join(tokens[features].mask(outliers))
    genders = recording_genders(screened["audio"])
    screened[features] = gender_z_scores(screened[features], genders, screened["phone"])
    screened = assign_transfer_groups(screened)
    summary = recording_feature_means(screened, FRICATIVE_FEATURES, ["phone", "group", "audio"])
    deltas = voice_reference_deltas(summary, strata=("phone",))
    results = ANALYSIS / "results"
    means_file = results / "fricative_by_sound_recording_means.csv"
    deltas_file = results / "fricative_by_sound_feature_deltas.csv"
    summary.to_csv(means_file, index=False)
    deltas.to_csv(deltas_file, index=False)
    plot_fricatives_by_sound(deltas_file)


def plot_fricatives_by_sound(deltas_file):
    sounds = pd.DataFrame([
        {"phone": phone, "sound": f"/{symbol}/",
         "voicing": "Voiced" if phone in VOICED_FRICATIVES else "Voiceless"}
        for phone, symbol in FRICATIVE_SYMBOLS.items()
    ])
    figure = ANALYSIS / "figures/fricatives_by_sound.png"
    y_label = "Absolute difference from voice reference (within-gender SD)"
    with TemporaryDirectory() as scratch:
        sound_file = Path(scratch) / "sounds.csv"
        sounds.to_csv(sound_file, index=False)
        subprocess.run(["Rscript", "--vanilla", "-", str(deltas_file), str(figure),
                        y_label, str(sound_file)], input=FEATURE_BOX_PLOT_R, text=True, check=True)


MATCH_ALPHA = 0.05

PERCEPTUAL_PLOT_R = """
suppressPackageStartupMessages(library(ggplot2))
args <- commandArgs(trailingOnly = TRUE)
v <- read.csv(args[1], fileEncoding = "UTF-8")
labels <- c(both = "Both", timbre_only = "Voice only",
            accent_only = "Accent only", neither = "Neither")
d <- as.data.frame(table(classification = factor(v$classification, levels = names(labels)),
                         model = factor(v$model, levels = c("openvoice", "seed_vc"))))
d <- reshape(d, idvar = "classification", timevar = "model", direction = "wide")
d$count <- d$Freq.openvoice + d$Freq.seed_vc
d$label <- sprintf("%d\n(OpenVoice %d, Seed-VC %d)", d$count, d$Freq.openvoice, d$Freq.seed_vc)
d$analyzed <- ifelse(d$classification %in% c("both", "timbre_only", "neither"),
                     as.character(d$classification), "not_analyzed")
d$classification <- factor(labels[as.character(d$classification)], levels = labels)
palette <- c(both = "#009E73", timbre_only = "#8A4F9E", neither = "#555555",
             not_analyzed = "#D5D9DD")
p <- ggplot(d, aes(classification, count, fill = analyzed)) +
  geom_col(width = 0.62) +
  geom_text(aes(label = label), vjust = -0.25, size = 3.6, lineheight = 0.95, color = "grey15") +
  scale_fill_manual(values = palette, breaks = c("both", "timbre_only", "neither", "not_analyzed"),
                    labels = c("Both", "Voice only", "Neither", "Not analyzed (n = 1)"),
                    name = NULL) +
  scale_y_continuous(limits = c(0, max(d$count) * 1.3), breaks = seq(0, 20, 2),
                     expand = expansion(mult = c(0, 0))) +
  labs(x = "Perceptual similarity (binomial test vs. chance, p < .05)",
       y = sprintf("Converted recordings (of %d)", nrow(v))) +
  theme_classic(base_size = 12) +
  theme(legend.position = "bottom", axis.text.x = element_text(size = 12, color = "grey10"))
ggsave(args[2], p, width = 7, height = 4.4, dpi = 300, bg = "white")
"""


def perceptual_voice_matches():
    folder = ROOT / "experiment/perceptual_analysis/results"
    keys = ["model", "group", "timbre", "source"]
    conditions = {"output_vs_sourceRef": "accent_ref", "output_vs_timbreRef": "timbre_ref"}
    experiments = {}
    for experiment in ("accent", "identity"):
        trials = pd.read_csv(folder / f"speaker_{experiment}_results.csv")
        trials = trials.loc[trials["condition"].isin(conditions)
                            & trials["response"].isin(["yes", "no"])].copy()
        trials["reference"] = trials["condition"].map(conditions)
        trials["same"] = trials["response"].eq("yes")
        scores = trials.groupby([*keys, "reference"])["same"].agg(
            yes_rate="mean", n_yes="sum", n_ratings="size"
        ).unstack()
        scores.columns = [f"{experiment}_{reference}_{statistic}"
                          for statistic, reference in scores.columns]
        experiments[experiment] = scores
    voices = pd.concat(experiments.values(), axis=1)
    if voices.empty or voices.isna().any().any():
        raise ValueError("Expected both reference comparisons in both experiments for each conversion")

    # A voice matches a reference when listeners said "same" significantly
    # more often than chance (one-sided exact binomial test against 0.5, alpha =
    # MATCH_ALPHA): "same accent" against the accent reference for accent_match,
    # "same speaker" against the timbre reference for timbre_match. Each voice is
    # then classified as both, accent_only, timbre_only, or neither.
    def above_chance(experiment, reference):
        prefix = f"{experiment}_{reference}"
        # P(X >= n_yes) under Binomial(n_ratings, 0.5).
        p = binom.sf(voices[f"{prefix}_n_yes"] - 1, voices[f"{prefix}_n_ratings"], 0.5)
        voices[f"{prefix}_p"] = p
        return p < MATCH_ALPHA

    voices["accent_match"] = above_chance("accent", "accent_ref")
    voices["timbre_match"] = above_chance("identity", "timbre_ref")
    voices["classification"] = np.select(
        [voices["accent_match"] & voices["timbre_match"], voices["accent_match"],
         voices["timbre_match"]],
        ["both", "accent_only", "timbre_only"], default="neither"
    )
    voices = voices.reset_index()
    voices["output_file"] = (
        "timbre-" + voices["timbre"] + "__source-" + voices["source"]
        + "__" + voices["model"] + ".wav"
    )
    return voices


def analyze_perceptual_matches():
    voices = perceptual_voice_matches()
    results = ANALYSIS / "results"
    figures = ANALYSIS / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    table = results / "perceptual_voice_matches.csv"
    voices.to_csv(table, index=False)
    subprocess.run(["Rscript", "--vanilla", "-", str(table), str(figures / "perceptual_groups.png")],
                   input=PERCEPTUAL_PLOT_R, text=True, check=True)
    print(pd.crosstab(voices["model"], voices["classification"], margins=True).to_string())


SONORANT_GROUP = {"W", "K", "L", "R"}
OBSTRUENT_GROUP = FRICATIVE_PHONES | {"P", "B", "T", "D", "G", "CH", "JH"}

WORD_ENERGY_FEATURES = {label: label for label in ("Vowels", "Sonorant group", "Obstruents")}


def plot_word_energy_deltas(summary):
    means = summary.rename(columns={"phone_class": "feature", "mean_deficit_z": "mean_value"})
    means["feature_label"] = means["feature"].map(WORD_ENERGY_FEATURES)
    plot_feature_deltas(means, "word_relative_energy")


def word_relative_energy(audio, words):
    """Return frame times and positive dB deficits relative to each word peak."""
    sound = Sound(str(audio))
    if sound.sampling_frequency != 16_000:
        sound = sound.resample(16_000)
    waveform = sound.values[0]
    rate = sound.sampling_frequency
    hop = int(round(rate * 0.005))
    width = int(round(rate * 0.0256))
    left = width // 2
    centers = np.arange(0, len(waveform), hop)
    times = centers / rate * 1000
    taper = np.hamming(width)
    deficits = np.full(len(centers), np.nan)
    for start, end, _ in words:
        first, stop = np.searchsorted(times, [start, end])
        levels = np.full(stop - first, np.nan)
        for index, center in enumerate(centers[first:stop]):
            begin = center - left
            if begin < 0 or begin + width > len(waveform):
                continue
            window = Sound(waveform[begin:begin + width] * taper, sampling_frequency=rate)
            energy = praat.call(window.to_spectrum(), "Get band energy", 100.0, 400.0)
            if np.isfinite(energy) and energy > 0:
                levels[index] = 10 * np.log10(energy)
        if np.isfinite(levels).any():
            deficits[first:stop] = np.nanmax(levels) - levels
    return times, deficits


def measure_word_relative_energy(job):
    audio, grid, _ = job
    words = [item for item in phone_intervals(grid, "words") if item[2].strip()]
    times, deficits = word_relative_energy(audio, words)
    word_starts = [word[0] for word in words]
    rows = []
    for start, end, label in phone_intervals(grid):
        phone = re.split(r"[_\s]", label.strip(), maxsplit=1)[0].rstrip("012")
        if phone in ALL_VOWEL_PHONES:
            phone_class = "Vowels"
        elif phone in SONORANT_GROUP:
            phone_class = "Sonorant group"
        elif phone in OBSTRUENT_GROUP:
            phone_class = "Obstruents"
        else:
            continue
        word_index = np.searchsorted(word_starts, (start + end) / 2, side="right") - 1
        if word_index < 0:
            continue
        word_start, word_end, word = words[word_index]
        first, stop = np.searchsorted(times, [max(start, word_start), min(end, word_end)])
        values = deficits[first:stop]
        if np.isfinite(values).any():
            rows.append({"group": recording_group(relative(audio)), "audio": relative(audio),
                         "word": word, "phone": phone, "phone_class": phone_class,
                         "start_ms": start, "end_ms": end, "deficit_db": np.nanmin(values)})
    return rows


def analyze_word_relative_energy(jobs, workers, mfa_options):
    jobs = fricative_alignment_jobs(perceptual_analysis_jobs(jobs), workers, *mfa_options)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(measure_word_relative_energy, jobs) for row in batch]
    tokens = perceptual_recordings(pd.DataFrame(rows)).sort_values(["audio", "start_ms"])
    tokens = tokens.reset_index(drop=True)
    results = ANALYSIS / "results"
    results.mkdir(parents=True, exist_ok=True)
    tokens.to_csv(results / "word_relative_energy_tokens.csv", index=False)
    summarize_word_energy(tokens)


def summarize_word_energy(tokens):
    # Screen within recording groups, then relabel outputs with their perceptual group.
    outliers = phone_feature_outliers(tokens, ["deficit_db"])["deficit_db"]
    kept = assign_transfer_groups(tokens.loc[~outliers])
    kept["deficit_z"] = gender_z_scores(
        kept[["deficit_db"]], recording_genders(kept["audio"]), kept["phone_class"]
    )["deficit_db"]
    summary = kept.groupby(["group", "audio", "phone_class"], as_index=False).agg(
        mean_deficit_z=("deficit_z", "mean"), n_tokens=("deficit_z", "size")
    )
    table = ANALYSIS / "results/word_relative_energy_recording_means.csv"
    summary.to_csv(table, index=False)
    plot_word_energy_deltas(summary)
    print(f"Retained {len(tokens) - outliers.sum():,} of {len(tokens):,} phones "
          f"across {summary.audio.nunique()} recordings after k=3 MAE filtering", flush=True)


VOT_FEATURES = {"vot_ms": "VOT"}
VOICELESS_STOPS = {"P", "T", "K"}
# Function words are usually reduced and unaspirated in running speech, and the
# aligner gives them a stressed vowel only for some speakers.
VOT_EXCLUDED_WORDS = {"to", "can"}


def stop_vot(sound, start, end):
    """Return Praat-measured VOT (ms) for a voiceless stop spanning start..end (s).

    The burst is the first rise of at least 12 dB over 3 ms in the intensity of
    the 2 kHz high-passed signal inside the stop (with 20 ms of alignment
    slack), falling back to the steepest rise. Voicing onset is the first
    glottal pulse after the burst (Praat cross-correlation point process) that
    starts a run of six pulses with periods under 1/75 s, which skips voicing
    carried into the closure and isolated pulses in aspiration noise.
    """
    part = sound.extract_part(from_time=max(start - 0.01, sound.xmin),
                              to_time=min(end + 0.15, sound.xmax), preserve_times=True)
    high = praat.call(part, "Filter (pass Hann band)", 2000, 0, 100)
    intensity = praat.call(high, "To Intensity", 800, 0.001, "no")
    times = np.array([praat.call(intensity, "Get time from frame number", frame + 1)
                      for frame in range(praat.call(intensity, "Get number of frames"))])
    levels = intensity.values[0]
    window = np.flatnonzero((times >= start) & (times <= end + 0.02))
    if len(window) < 4:
        return np.nan
    rises = levels[window[3:]] - levels[window[:-3]]
    sharp = np.flatnonzero(rises >= 12)
    burst = times[window[3:][sharp[0] if len(sharp) else np.argmax(rises)]]

    pitch = praat.call(part, "To Pitch (cc)", 0.001, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
    pulses = praat.call([part, pitch], "To PointProcess (cc)")
    pulse_times = np.array([praat.call(pulses, "Get time from index", index + 1)
                            for index in range(praat.call(pulses, "Get number of points"))])
    periods = np.diff(pulse_times)
    steady = [index for index in range(len(pulse_times) - 5)
              if pulse_times[index] > burst + 0.002 and (periods[index:index + 5] < 1 / 75).all()]
    if not steady:
        return np.nan
    vot = 1000 * (pulse_times[steady[0]] - burst)
    return vot if 0 <= vot <= 150 else np.nan


def measure_vot(job):
    """Measure VOT in word-initial /p t k/ of content words before a stressed vowel."""
    audio, grid, _ = job
    sound = Sound(str(audio))
    words = [item for item in phone_intervals(grid, "words") if item[2].strip()]
    word_starts = {round(start): word for start, _, word in words}
    phones = [item for item in phone_intervals(grid) if item[2].strip()]
    rows = []
    for (start, end, label), (_, _, following) in zip(phones, phones[1:]):
        phone = re.split(r"[_\s]", label.strip(), maxsplit=1)[0]
        vowel = re.split(r"[_\s]", following.strip(), maxsplit=1)[0]
        if (phone not in VOICELESS_STOPS or round(start) not in word_starts
                or word_starts[round(start)].lower() in VOT_EXCLUDED_WORDS
                or not vowel.endswith("1") or vowel.rstrip("012") not in ALL_VOWEL_PHONES):
            continue
        vot = stop_vot(sound, start / 1000, end / 1000)
        if np.isfinite(vot):
            rows.append({"group": recording_group(relative(audio)), "audio": relative(audio),
                         "word": word_starts[round(start)], "phone": phone,
                         "start_ms": start, "vot_ms": vot})
    return rows


def analyze_vot(jobs, workers, mfa_options):
    jobs = fricative_alignment_jobs(perceptual_analysis_jobs(jobs), workers, *mfa_options)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(measure_vot, jobs) for row in batch]
    tokens = perceptual_recordings(pd.DataFrame(rows)).sort_values(["audio", "start_ms"])
    tokens = tokens.reset_index(drop=True)
    results = ANALYSIS / "results"
    results.mkdir(parents=True, exist_ok=True)
    tokens.to_csv(results / "vot_tokens.csv", index=False)
    summarize_vot(tokens)


def summarize_vot(tokens):
    # Screen within recording groups, then relabel outputs with their perceptual group.
    outliers = phone_feature_outliers(tokens, ["vot_ms"])["vot_ms"]
    kept = assign_transfer_groups(tokens.loc[~outliers])
    kept["vot_z"] = gender_z_scores(kept[["vot_ms"]], recording_genders(kept["audio"]))["vot_ms"]
    summary = kept.groupby(["group", "audio"], as_index=False).agg(
        mean_value=("vot_z", "mean"), n_tokens=("vot_z", "size")
    ).assign(feature="vot_ms", feature_label=VOT_FEATURES["vot_ms"])
    summary.to_csv(ANALYSIS / "results/vot_recording_means.csv", index=False)
    plot_feature_deltas(summary, "vot")
    print(f"Retained {len(tokens) - outliers.sum():,} of {len(tokens):,} stop tokens "
          f"across {summary.audio.nunique()} recordings after k=3 MAE filtering", flush=True)
    print(summary.groupby("group")["mean_value"].describe()[["count", "mean", "std", "min", "max"]]
          .round(1).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--mfa-bin", default="mfa")
    parser.add_argument("--mfa-dictionary", default="english_us_arpa")
    parser.add_argument("--mfa-acoustic-model", default="english_us_arpa")
    parser.add_argument("--refresh-labels", action="store_true",
                        help="Reapply TextGrids to existing VSPY outputs")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--perceptual-only", action="store_true",
                        help="Classify tested outputs using the two listening experiments")
    stages.add_argument("--vowel-deltas-only", action="store_true",
                        help="Plot paired reference deltas from saved vowel means")
    stages.add_argument("--word-energy-only", action="store_true",
                        help="Plot paired deltas for word-relative 100–400 Hz energy")
    stages.add_argument("--spectral-tilt-only", action="store_true",
                        help="Plot corrected vowel spectral-tilt deltas")
    stages.add_argument("--vot-only", action="store_true",
                        help="Run the Praat VOT delta analysis for word-initial /p t k/")
    stages.add_argument("--fricatives-only", action="store_true",
                        help="Run the fricative spectral-moment delta analysis")
    stages.add_argument("--vowel-features-only", action="store_true",
                        help="Run the middle-third acoustic-feature boxplots")
    stages.add_argument("--vowels-only", action="store_true",
                        help="Run the vowel analysis without waiting for the full VSPY batch")
    args = parser.parse_args()
    mfa_options = (args.mfa_bin, args.mfa_dictionary, args.mfa_acoustic_model)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.vowel_deltas_only:
        means = pd.read_csv(ANALYSIS / "results/vowel_feature_recording_means.csv", float_precision="round_trip")
        plot_feature_deltas(means, "vowel")
        return 0
    if args.perceptual_only:
        analyze_perceptual_matches()
        return 0
    audio_paths, grids = discover()
    if not audio_paths:
        parser.error("No audio files found in the repository")
    groups = defaultdict(list)
    vowel_jobs = []
    for audio in audio_paths:
        grid = find_grid(audio, grids)
        output = ANALYSIS / "data" / (relative(audio) + ".vspy.csv.gz")
        job = (audio, grid, output)
        if recording_group(relative(audio)):
            vowel_jobs.append(job)
        if not (args.vowels_only or args.vowel_features_only or args.fricatives_only
                or args.spectral_tilt_only or args.word_energy_only or args.vot_only):
            groups[hashlib.sha256(audio.read_bytes()).digest()].append(job)
    if args.word_energy_only:
        analyze_word_relative_energy(vowel_jobs, args.jobs, mfa_options)
        return 0
    if args.vot_only:
        analyze_vot(vowel_jobs, args.jobs, mfa_options)
        return 0
    if args.vowel_features_only or args.fricatives_only or args.spectral_tilt_only:
        segment = "spectral_tilt" if args.spectral_tilt_only else "fricative" if args.fricatives_only else "vowel"
        analyze_segment_features(vowel_jobs, args.jobs, segment, mfa_options)
        return 0
    if args.vowels_only:
        analyze_vowels(vowel_jobs, args.jobs)
        return 0
    print(f"Found {len(audio_paths)} recordings ({len(groups)} unique audio files)", flush=True)

    pending_combined = sum(recording_group(relative(audio)) is not None for audio in audio_paths)
    ordered_groups = sorted(groups.values(), key=lambda group: not any(
        recording_group(relative(audio)) for audio, _, _ in group
    ))
    rows = []
    combined_ok = pending_combined == 0
    (ANALYSIS / "results").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(extract_group, group, args.refresh_labels) for group in ordered_groups]
        for future in as_completed(futures):
            batch = future.result()
            rows.extend(batch)
            if pending_combined:
                pending_combined -= sum(recording_group(row["audio"]) is not None for row in batch)
                if pending_combined == 0:
                    combined_ok = concatenate_features(pd.DataFrame(rows).sort_values("audio"))
            for row in batch:
                if row["error"]:
                    print(f'{row["audio"]}: {row["error"]}', flush=True)
            if len(rows) % 25 < len(batch) or len(rows) == len(audio_paths):
                print(f"Processed {len(rows)}/{len(audio_paths)} recordings", flush=True)
    inventory = pd.DataFrame(rows).sort_values("audio")
    for name in ("figures", "results"):
        (ANALYSIS / name).mkdir(parents=True, exist_ok=True)
    inventory.to_csv(ANALYSIS / "results" / "extraction_inventory.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    successful = inventory[inventory["error"] == ""].copy()
    successful["project_folder"] = successful["audio"].str.split("/").str[0]
    successful["other_frames"] = successful["frames"] - successful["phone_frames"]
    coverage = successful.groupby("project_folder")[["phone_frames", "other_frames"]].sum()
    if not coverage.empty:
        ax = (coverage / 1000).plot.barh(stacked=True, figsize=(8, 4), color=["#24678a", "#c4cdd5"])
        ax.set_xlabel("Extracted audio (seconds)")
        ax.set_ylabel("")
        ax.legend(["Phone-labeled frames", "Frames without a phone label"])
        ax.figure.tight_layout()
        ax.figure.savefig(ANALYSIS / "figures" / "phone_label_coverage.png", dpi=160)
        plt.close(ax.figure)
    print(f"Extracted {len(successful)}/{len(inventory)} recordings, "
          f"{successful['textgrid'].ne('').sum()} with a matching TextGrid, "
          f"{successful['frames'].sum():,} frames", flush=True)
    if vowel_jobs:
        analyze_vowels(vowel_jobs, args.jobs)
        analyze_segment_features(vowel_jobs, args.jobs, "vowel")
        analyze_segment_features(vowel_jobs, args.jobs, "fricative", mfa_options)
        analyze_segment_features(vowel_jobs, args.jobs, "spectral_tilt")
        analyze_word_relative_energy(vowel_jobs, args.jobs, mfa_options)
        analyze_vot(vowel_jobs, args.jobs, mfa_options)
    return int(not combined_ok or inventory["error"].ne("").any())


if __name__ == "__main__":
    raise SystemExit(main())
