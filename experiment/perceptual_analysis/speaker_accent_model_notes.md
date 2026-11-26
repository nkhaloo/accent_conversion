# Accent experiment model

Run `Rscript experiment/perceptual_analysis/speaker_accent_mixed_model.R`.
The script fits one binomial logistic mixed model and prints one summary.

```r
same_accent ~ 0 + model_tier + tier:accent_vs_voice +
    tier:seedvc_accent_vs_voice +
    (1 + accent_vs_voice | participant) + (1 | item)
```

`model_tier` is the four-level model–rank group factor. Output-Accent is +0.5 and Output-Voice is -0.5.
`seedvc` is 0 for OpenVoice and 1 for SeedVC; `seedvc_accent_vs_voice`
is its product with centered trial type.

The two `tier:accent_vs_voice` coefficients give OpenVoice's trial-type
difference within each rank group. The two `tier:seedvc_accent_vs_voice`
coefficients directly test the model × trial-type interaction within each
rank group: SeedVC's difference minus OpenVoice's difference. SeedVC's own
difference equals the baseline slope plus the interaction; this summary does
not provide a separate p-value for that sum. All eight fixed-effect parameters
are retained. This is the same fitted model as the earlier equivalent
parameterizations, now fit once with interactions printed directly.

The four `model_tier` intercepts are midpoint conditional log odds across trial
types, not tests of between-model differences. Coefficients are log-odds
contrasts, not percentage-point differences.

## Results on the saved data

| Contrast printed in the single summary | Beta | Unadjusted p |
| --- | ---: | ---: |
| OpenVoice bottom 5: Accent minus Voice | 2.4168 | 0.0000168 |
| OpenVoice top 5: Accent minus Voice | 2.6293 | 0.0000040 |
| Bottom 5 interaction: SeedVC gap minus OpenVoice gap | -1.1349 | 0.14565 |
| Top 5 interaction: SeedVC gap minus OpenVoice gap | -2.4746 | 0.00242 |

Recording trial-type slopes were removed after the initial model produced a singular fit (recording intercept/slope correlation -1). Participant slopes and recording intercepts remain.
The fit completed without convergence warnings and is nonsingular; AIC 1084.9,
985 observations, 100 participants, and 20 recordings. These checks are not a
full model diagnostic assessment.

All p-values are unadjusted two-sided Wald tests from `summary()`. The
comparisons were selected after inspecting the data. A significant relative
difference does not establish absolute high/low match probabilities, and a
nonsignificant contrast does not establish equivalence. Inference concerns
these selected top/bottom recordings, not all model outputs.
