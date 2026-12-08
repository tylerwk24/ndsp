[Home](../README.md) · [Background](Background.md) · [Methods](Methods.md) · **Results** · [Discussion](Discussion.md)

# Results

The original 96-channel recording required 37.5 Mb/s, which lossless compression reduced to 30.7 Mb/s. Keeping only the threshold crossings (TC) and spiking-band power (SBP) reduced the rate to 92.8 kb/s. All three decoders produced identical predictions across these conditions because each received the same features.

![Rates and decoder scores for eight representations](../results/figures/highlights/link_budget.png)

**Figure 1. Transmission rate and decoding accuracy for selected representations.** **a**, Points indicate median transmission rates, including framing and calibration costs, on a logarithmic scale. **b**, Symbols indicate median test R² for ridge regression, the Kalman filter and the long short-term memory network (LSTM). Horizontal intervals are 95% bootstrap confidence intervals from 10,000 resamples of the 26 recording dates. The broadband and DEFLATE conditions use TC + SBP at the receiver. MAND denotes the mean absolute delayed voltage difference. Projected MAND features use eight bits per principal component (PC).

## Feature selection and precision

With the long short-term memory network (LSTM), the mean absolute delayed voltage difference (MAND) gave higher median test R² than TC and SBP together. The median rose from 0.700 to 0.755 when we used adjacent voltage samples and to 0.760 when we separated the samples by nine intervals. We used the nine-sample delay for the remaining comparisons.

At four bits per electrode, MAND required 8.33 kb/s and improved LSTM predictions over the reference in all 28 sessions. The median increase in R² was 0.073 (95% confidence interval, 0.061 to 0.086). The corresponding change was smaller for ridge regression (0.008, −0.015 to 0.015) and negative for the Kalman filter (−0.021, −0.041 to −0.006).

![Paired changes relative to broadband and full-precision MAND](../results/figures/highlights/paired_gain.png)

**Figure 2. Paired effects of feature representation and quantization.** **a**, Each point gives the test R² for four-bit lag-nine MAND minus the broadband reference for the same session and decoder. **b**, Differences compare quantized and full-precision lag-nine MAND using the LSTM. Diamonds indicate median paired differences. Horizontal lines indicate 95% confidence intervals from resampling recording dates and may be narrower than the symbols. Positive values favour the first condition. Vertical displacement separates overlapping observations.

Comparing MAND with its full-precision version shows how much accuracy changed with quantization alone. At four bits, the median change in LSTM R² was 0.0013 (−0.0017 to 0.0044). At two bits, it was −0.052 (−0.065 to −0.045). At lower rates, reducing the number of values offered another way to compress MAND. Retaining 16 principal components at eight bits each gave nearly the same median R² as two-bit MAND (0.708 and 0.710, respectively) at a lower rate (3.32 and 4.49 kb/s).

![LSTM performance by quantizer precision and projection rank](../results/figures/highlights/feature_tradeoff.png)

**Figure 3. Effects of feature precision and dimensionality on recurrent decoding.** **a**, Each electrode contributed either one lag-nine MAND value or two features (TC and SBP) at the indicated precision. **b**, Each retained principal component was encoded at eight bits. Points indicate session medians and vertical lines indicate 95% confidence intervals from resampling recording dates. The dashed line marks the median broadband reference. The panels use different vertical scales. Equal precision in **a** corresponds to different payload sizes for the two representations.

At approximately 8.34 kb/s, we could compare four-bit MAND with two bits each for TC and SBP. MAND gave higher scores in all 28 sessions for ridge regression and the LSTM and in 17 sessions for the Kalman filter. Increasing TC and SBP to four bits each required 16.0 kb/s. At this precision, none of the three decoders fell more than 0.02 R² below its broadband reference in any session.

Choosing the lowest acceptable rate separately for each session was less consistent. The condition selected during validation met the same criterion on the test data in 21 sessions for ridge regression, 22 for the Kalman filter and 21 for the LSTM.

## Waveform compression

At 16 coefficients per block, all three transforms required 5.04 Mb/s. The discrete cosine transform (DCT) reconstructed the voltage with less error than Haar wavelets in 25 of 28 sessions. Haar nevertheless recovered threshold crossings more accurately in 27 sessions (median F₁, 0.727 versus 0.050) and yielded higher LSTM scores in 26 (median R², 0.671 versus 0.608). Daubechies-4 wavelets were intermediate on both measures. Despite poor crossing recovery, the DCT reconstruction closely preserved changes in spiking-band power over time (median correlation, 0.992). Differences in decoding narrowed at 64 coefficients.

![Threshold-crossing recovery and velocity prediction for matched transform budgets](../results/figures/highlights/transforms.png)

**Figure 4. Event recovery and motor decoding at matched coefficient budgets.** **a**, F₁ measures agreement between threshold crossings detected in reconstructed and original voltage on the same electrode. **b**, The LSTM used TC and SBP extracted after reconstruction. Each transform retained the largest coefficients by magnitude in 256-sample blocks. Points indicate medians and vertical lines span the interquartile range across sessions. Symbols are offset horizontally for clarity.

[Paired estimates](../results/tables/paired_statistics.csv) · [Validation selections](../results/tables/validation_selections.csv) · [Vector figures](../results/figures/highlights/)
