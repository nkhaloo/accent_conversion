# Speaker identity experiment model

Run `Rscript experiment/perceptual_analysis/speaker_identity_mixed_model.R`.
The script fits one binomial logistic mixed model and prints one summary.

```r
same_speaker ~ 0 + model_tier + tier:accent_vs_voice +
    tier:seedvc_accent_vs_voice +
    (1 + accent_vs_voice | participant) + (1 + accent_vs_voice | item)
```

`model_tier` is the four-level model–rank group factor. Output-Accent is +0.5 and Output-Voice is -0.5, matching the accent experiment.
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
| OpenVoice bottom 5: Accent minus Voice | -2.8384 | 0.0000175 |
| OpenVoice top 5: Accent minus Voice | -1.9539 | 0.00264 |
| Bottom 5 interaction: SeedVC gap minus OpenVoice gap | -0.7907 | 0.39520 |
| Top 5 interaction: SeedVC gap minus OpenVoice gap | -4.3168 | 0.0000126 |

Participant and recording random intercepts and trial-type slopes are retained.
The fit completed without convergence warnings and is nonsingular; AIC 1710.0,
1851 observations, 100 participants, and 20 recordings. These checks are not a
full model diagnostic assessment.

All p-values are unadjusted two-sided Wald tests from `summary()`. The
comparisons were selected after inspecting the data. A significant relative
difference does not establish absolute high/low match probabilities, and a
nonsignificant contrast does not establish equivalence. Inference concerns
these selected top/bottom recordings, not all model outputs.
