#!/usr/bin/env Rscript
# Are converted vowels (F1/F2) closer to the paired timbre reference or to the
# paired accent reference?
#
# For every output token we measure its Euclidean F1/F2 distance to the mean of
# the same vowel in (a) the output's own accent (style) reference recording and
# (b) the output's own timbre reference recording, and take
#
#     advantage = d(accent reference) - d(timbre reference)
#
# Positive values mean the token sits closer to the timbre reference. Each
# perceptual group x vowel cell is tested with an intercept-only mixed model
# (random intercept per output recording, Satterthwaite df), so the output
# recording, not the token, is the unit of inference. Holm correction is applied
# across the 12 group x vowel tests. A recording-level exact Wilcoxon signed-rank
# test on per-recording mean advantages is reported alongside.
#
# Two formant scales are analyzed:
#   bark    - raw formants on the Bark scale (Traunmüller 1990)
#   lobanov - formants z-scored within each recording over all of its vowel
#             tokens, which removes speaker-level vocal-tract scaling and leaves
#             relative vowel quality
#
# Run from the repository root:  Rscript acoustic_analysis/src/vowel_reference_similarity.R

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(lmerTest)
})

invisible(Sys.setlocale("LC_CTYPE", "en_US.UTF-8"))  # IPA vowel labels
root <- "acoustic_analysis"
edge <- read.csv(file.path(root, "results/edge_vowel_tokens.csv"), encoding = "UTF-8")
all_tokens <- read.csv(file.path(root, "results/vowel_tokens.csv"), encoding = "UTF-8")
voices <- read.csv(file.path(root, "results/perceptual_voice_matches.csv"))

groups <- c(both = "Both", timbre_only = "Voice only", neither = "Neither")
vowels <- c("i", "u", "æ", "ɑ")
bark <- function(f) 26.81 * f / (1960 + f) - 0.53

# Lobanov statistics per recording from all of its (unscreened) vowel tokens.
lobanov <- all_tokens |>
  group_by(audio) |>
  summarise(F1_mu = mean(F1), F1_sd = sd(F1), F2_mu = mean(F2), F2_sd = sd(F2), .groups = "drop")

edge <- edge |>
  left_join(lobanov, by = "audio") |>
  mutate(bark_F1 = bark(F1), bark_F2 = bark(F2),
         lobanov_F1 = (F1 - F1_mu) / F1_sd, lobanov_F2 = (F2 - F2_mu) / F2_sd)
stopifnot(!anyNA(edge$lobanov_F1))

scaled <- edge |>
  mutate(token = row_number()) |>
  select(token, audio, group, vowel, bark_F1, bark_F2, lobanov_F1, lobanov_F2) |>
  pivot_longer(c(starts_with("bark_"), starts_with("lobanov_")),
               names_to = c("scale", "formant"), names_sep = "_") |>
  pivot_wider(names_from = formant, values_from = value)

ref_means <- scaled |>
  filter(group %in% c("accent_reference", "timbre_reference")) |>
  group_by(audio, scale, vowel) |>
  summarise(ref_F1 = mean(F1), ref_F2 = mean(F2), ref_n = n(), .groups = "drop")

pairs <- voices |>
  filter(classification %in% names(groups)) |>
  transmute(output_file, classification, model,
            accent_audio = paste0("source_audio/style_reference/", source, ".wav"),
            timbre_audio = paste0("source_audio/timbre_reference/", timbre, ".wav"))

outputs <- scaled |>
  filter(group %in% c("openvoice", "seedvc")) |>
  mutate(output_file = basename(audio)) |>
  inner_join(pairs, by = "output_file")
stopifnot(n_distinct(outputs$output_file) == nrow(pairs))

attach_ref <- function(d, column, prefix) {
  refs <- ref_means |> rename_with(~ sub("^ref", prefix, .x), starts_with("ref"))
  d |> left_join(refs, by = setNames(c("audio", "scale", "vowel"), c(column, "scale", "vowel")))
}
tokens <- outputs |>
  attach_ref("accent_audio", "acc") |>
  attach_ref("timbre_audio", "tim") |>
  mutate(d_accent = sqrt((F1 - acc_F1)^2 + (F2 - acc_F2)^2),
         d_timbre = sqrt((F1 - tim_F1)^2 + (F2 - tim_F2)^2),
         advantage = d_accent - d_timbre,
         group = factor(groups[classification], levels = groups),
         vowel = factor(vowel, levels = vowels))
stopifnot(!anyNA(tokens$advantage))

recordings <- tokens |>
  group_by(scale, group, vowel, output_file, model) |>
  summarise(n_tokens = n(), d_accent = mean(d_accent), d_timbre = mean(d_timbre),
            advantage = mean(advantage), .groups = "drop")

fit_cell <- function(d) {
  rec <- recordings |> filter(scale == d$scale[1], group == d$group[1], vowel == d$vowel[1])
  m <- suppressMessages(lmer(advantage ~ 1 + (1 | output_file), data = d))
  co <- summary(m)$coefficients
  ci <- suppressMessages(confint(m, parm = "(Intercept)", method = "Wald"))
  w <- wilcox.test(rec$advantage, mu = 0, exact = TRUE)
  tibble(n_recordings = nrow(rec), n_tokens = nrow(d),
         mean_d_accent = mean(rec$d_accent), mean_d_timbre = mean(rec$d_timbre),
         estimate = co[1, "Estimate"], ci_low = ci[1, 1], ci_high = ci[1, 2],
         df = co[1, "df"], t = co[1, "t value"], p_lmm = co[1, "Pr(>|t|)"],
         n_closer_to_timbre = sum(rec$advantage > 0), p_wilcoxon = w$p.value)
}

cells <- tokens |>
  group_by(scale, group, vowel) |>
  group_modify(~ fit_cell(mutate(.x, scale = .y$scale, group = .y$group, vowel = .y$vowel))) |>
  group_by(scale) |>
  mutate(p_lmm_holm = p.adjust(p_lmm, "holm"),
         p_wilcoxon_holm = p.adjust(p_wilcoxon, "holm")) |>
  ungroup()

# Pooled over vowels within each group: advantage ~ vowel + (1 | recording),
# testing the vowel-averaged advantage (sum-to-zero contrasts).
pooled <- tokens |>
  group_by(scale, group) |>
  group_modify(function(d, key) {
    m <- suppressMessages(lmer(advantage ~ vowel + (1 | output_file), data = d,
                               contrasts = list(vowel = "contr.sum")))
    co <- summary(m)$coefficients["(Intercept)", ]
    tibble(n_recordings = n_distinct(d$output_file), estimate = co[["Estimate"]],
           df = co[["df"]], t = co[["t value"]], p = co[["Pr(>|t|)"]])
  }) |>
  ungroup()

results <- file.path(root, "results")
write.csv(recordings, file.path(results, "vowel_reference_similarity_recordings.csv"), row.names = FALSE)
write.csv(cells, file.path(results, "vowel_reference_similarity_tests.csv"), row.names = FALSE)
write.csv(pooled, file.path(results, "vowel_reference_similarity_pooled.csv"), row.names = FALSE)

fmt_p <- function(p) ifelse(p < .001, "<.001", sprintf("%.3f", p))
options(width = 200)
for (s in c("bark", "lobanov")) {
  cat(sprintf("\n=== %s: advantage = d(accent ref) - d(timbre ref); > 0 means closer to timbre ref ===\n", s))
  cells |> filter(scale == s) |>
    transmute(group, vowel, n = n_recordings, d_acc = round(mean_d_accent, 2),
              d_tim = round(mean_d_timbre, 2), adv = round(estimate, 2),
              CI = sprintf("[%.2f, %.2f]", ci_low, ci_high),
              closer = sprintf("%d/%d", n_closer_to_timbre, n_recordings),
              p_lmm = fmt_p(p_lmm), p_holm = fmt_p(p_lmm_holm), p_wilcox = fmt_p(p_wilcoxon)) |>
    as.data.frame() |> print(row.names = FALSE)
  cat("Pooled over vowels:\n")
  pooled |> filter(scale == s) |>
    transmute(group, n = n_recordings, adv = round(estimate, 2), df = round(df, 1),
              t = round(t, 2), p = fmt_p(p)) |>
    as.data.frame() |> print(row.names = FALSE)
}

scale_labels <- c(bark = "Raw formants (Bark)",
                  lobanov = "Speaker-normalized formants (Lobanov z)")
stars <- cells |>
  mutate(label = case_when(p_lmm_holm < .001 ~ "***", p_lmm_holm < .01 ~ "**",
                           p_lmm_holm < .05 ~ "*", TRUE ~ ""))
palette <- c("Both" = "#009E73", "Voice only" = "#8A4F9E", "Neither" = "#555555")
p <- ggplot(recordings, aes(group, advantage, color = group)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
  geom_point(position = position_jitter(width = 0.12, height = 0, seed = 1),
             alpha = 0.45, size = 1.6) +
  geom_pointrange(data = stars, aes(y = estimate, ymin = ci_low, ymax = ci_high),
                  size = 0.45, linewidth = 0.8) +
  geom_text(data = stars, aes(y = ci_high, label = label), vjust = -0.4,
            color = "grey10", size = 4.5) +
  facet_grid(scale ~ vowel, scales = "free_y", labeller = labeller(scale = scale_labels)) +
  scale_color_manual(values = palette, guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0.08, 0.18))) +
  labs(x = NULL,
       y = "d(accent ref) − d(timbre ref)\n← closer to accent ref     closer to timbre ref →") +
  theme_bw(base_size = 12) +
  theme(strip.text.x = element_text(size = 15, face = "bold"),
        strip.background = element_rect(fill = "grey95"),
        panel.grid.minor = element_blank())
ggsave(file.path(root, "figures/vowel_reference_similarity.png"), p,
       width = 11, height = 6.5, dpi = 300, bg = "white")
cat("\nSaved results/vowel_reference_similarity_*.csv and figures/vowel_reference_similarity.png\n")
