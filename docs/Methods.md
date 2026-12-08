[Home](../README.md) · [Background](Background.md) · **Methods** · [Results](Results.md) · [Discussion](Discussion.md)

# Methods

We analyzed [28 sessions](../results/sessions.csv) from the [O’Doherty et al. dataset](https://doi.org/10.5281/zenodo.3854034), which includes recordings from the primary motor cortex of a macaque performing a reaching task. Across approximately 4.6 hours of activity, we used signals from 96 electrodes to estimate horizontal and vertical cursor velocity every 50 ms. For our reference analysis, we summarized the preceding 200 ms of activity on each electrode by counting threshold crossings (TC) and measuring spiking-band power (SBP). We evaluated every condition on the same electrodes and movements as the reference.

We first compressed the voltage recordings and measured how accurately we could recover the waveform, detect the same threshold crossings and predict velocity from TC and SBP. We then extracted features directly from the original voltage. Keeping TC and SBP at their original precision gave us identical decoder inputs and established the data rate required to reproduce the reference predictions from the features alone. To examine whether both measures were necessary, we evaluated each separately and compared them with other measures of neural activity. For the final experiment, we selected the conventional TC and SBP pair and the mean absolute delayed voltage difference (MAND) described by [Xu et al.](https://doi.org/10.1038/s42003-026-10144-9). For each feature set, we compared reducing the number of bits per value with reducing the number of values through principal component analysis (PCA), and data rates included framing and calibration information.

We repeated all 44 conditions with ridge regression, a Kalman filter and a long short-term memory network (LSTM) to determine whether the same compression methods performed well across decoders. Within each session, we trained on the first 60% of the recording, used the next 20% for validation and tested on the final 20%. We also used the validation period to select the lowest data rate at which each decoder came within 0.02 R² of its reference score or exceeded it. We then examined how often that choice met the same criterion later in the recording.

We report test R² averaged over the two velocity components and, for the LSTM, over three independent training runs. Because some sessions were easier to decode than others, we calculated differences between conditions within each session before taking the median across sessions. We estimated 95% confidence intervals by resampling the 26 recording dates 10,000 times, keeping sessions from the same date together. The intervals apply to individual comparisons without adjustment for the number of conditions tested.

<details>
<summary>Feature definitions, compression settings and frequency response</summary>

The [waveform experiment](../src/ndsp/packets.py) comprised 20 conditions. Each packet covered 50 ms.

| Method | Settings and operation |
|---|---|
| Broadband and DEFLATE | We transmitted 16-bit samples directly or applied lossless DEFLATE compression at level 1. |
| Uniform quantization | We used 4 or 8 bits over the amplitude range of each electrode and packet. |
| μ-law companding | We applied logarithmic compression before uniform quantization at 4 or 8 bits and inverted the mapping at the receiver. |
| Resampling | We used polyphase filtering to reduce the rate to 5 or 10 kHz, transmitted 16-bit samples and restored the original sample rate. |
| Discrete cosine transform (DCT) | We retained 8, 16 or 64 cosine coefficients per 256-sample block. |
| Haar and Daubechies-4 wavelets | We retained 8, 16 or 64 coefficients across scales for each wavelet basis and block. |
| Spatial PCA | We retained 4, 8 or 16 components across electrodes and encoded each at 16 bits. |

A uniform quantizer with $b$ bits uses $2^b$ equally spaced levels over the selected range. For μ-law, we scaled each electrode using the larger absolute value of the 0.1st and 99.9th percentiles in the first 2 s of training, clipped the normalized voltage to $[-1,1]$ and applied

$$g(x)=\mathrm{sign}(x)\frac{\log(1+255|x|)}{\log(256)}.$$

Temporal transforms used 16 bits each for the coefficient and its location. We repeated the final sample to complete partial blocks, set omitted coefficients to zero and removed padding after inversion. Spatial PCA used the first 2 s of training to estimate the mean $\mu$ and leading directions $U_k$. We projected $z=U_k^\top(x-\mu)$ and reconstructed $\hat{x}=\mu+U_k\hat{z}$.

The eight [feature conditions](../src/ndsp/features.py) used the following electrode-level measures. Bandpass filters were causal Butterworth filters of prototype order three.

| Feature | Definition |
|---|---|
| TC | Downward crossings of −4.5 times the estimated noise scale after filtering at 300–5,000 Hz |
| SBP | Mean squared voltage at 300–1,000 Hz |
| TC + SBP | Both measures on every electrode |
| Events | Supplied spike counts pooled across units on each electrode |
| Local field potential power | Mean squared voltage at 8–100 Hz |
| Wavelet detail power | Mean squared level-four Daubechies-4 detail coefficients |
| MAND, lag 1 or 9 | Mean absolute difference between samples separated by the specified delay |

We estimated the TC noise scale as the median absolute filtered voltage divided by 0.67449 over the first 2 s of training. For a delay of $d$ samples, MAND averages $|x[t]-x[t-d]|$. The magnitude response of the linear differencing stage is $2|\sin(\pi f d/f_s)|$ at frequency $f$ and sampling rate $f_s$.

![Frequency response of the two differencing filters](../results/figures/highlights/mand_gain.png)

**Frequency selectivity of delayed differencing.** The curves show the amplitude response of the subtraction preceding rectification and averaging. Both delays suppress slowly varying voltage. At the acquisition rate of 24.4 kHz, a delay of nine samples produces a first maximum near 1.36 kHz and further maxima at higher frequencies.

The 16 feature compression conditions applied eight settings to each of two inputs, TC + SBP (192 values) and lag-nine MAND (96 values). Direct quantization used 2, 4 or 8 bits per value. PCA used standardized training features and retained 2, 4, 8, 16 or 32 components at 8 bits each. Quantizer limits were the 0.1st and 99.9th training percentiles. Feature rates included a four-byte header per update.

</details>

<details>
<summary>Complete list of 44 conditions with identifiers used in the results tables</summary>

| # | Experiment | Method |
|---|---|---|
| 1 | I | `Raw` |
| 2 | I | `DEFLATE` |
| 3 | I | `Uniform b4` |
| 4 | I | `Uniform b8` |
| 5 | I | `Mu-law b4` |
| 6 | I | `Mu-law b8` |
| 7 | I | `Resample 10000 b16` |
| 8 | I | `Resample 5000 b16` |
| 9 | I | `DCT largest k8 L256 b16` |
| 10 | I | `DCT largest k16 L256 b16` |
| 11 | I | `DCT largest k64 L256 b16` |
| 12 | I | `DWT haar k8 L256 b16 jmax largest` |
| 13 | I | `DWT haar k16 L256 b16 jmax largest` |
| 14 | I | `DWT haar k64 L256 b16 jmax largest` |
| 15 | I | `DWT db4 k8 L256 b16 jmax largest` |
| 16 | I | `DWT db4 k16 L256 b16 jmax largest` |
| 17 | I | `DWT db4 k64 L256 b16 jmax largest` |
| 18 | I | `Spatial PCA 4` |
| 19 | I | `Spatial PCA 8` |
| 20 | I | `Spatial PCA 16` |
| 21 | II | `TC` |
| 22 | II | `SBP` |
| 23 | II | `TC + SBP` |
| 24 | II | `Events` |
| 25 | II | `LFP power` |
| 26 | II | `Wavelet detail power` |
| 27 | II | `MAND lag 1` |
| 28 | II | `MAND lag 9` |
| 29 | III | `TC + SBP · 2 bit` |
| 30 | III | `TC + SBP · 4 bit` |
| 31 | III | `TC + SBP · 8 bit` |
| 32 | III | `TC + SBP · PCA 2 · 8 bit` |
| 33 | III | `TC + SBP · PCA 4 · 8 bit` |
| 34 | III | `TC + SBP · PCA 8 · 8 bit` |
| 35 | III | `TC + SBP · PCA 16 · 8 bit` |
| 36 | III | `TC + SBP · PCA 32 · 8 bit` |
| 37 | III | `MAND lag 9 · 2 bit` |
| 38 | III | `MAND lag 9 · 4 bit` |
| 39 | III | `MAND lag 9 · 8 bit` |
| 40 | III | `MAND lag 9 · PCA 2 · 8 bit` |
| 41 | III | `MAND lag 9 · PCA 4 · 8 bit` |
| 42 | III | `MAND lag 9 · PCA 8 · 8 bit` |
| 43 | III | `MAND lag 9 · PCA 16 · 8 bit` |
| 44 | III | `MAND lag 9 · PCA 32 · 8 bit` |

</details>

<details>
<summary>Decoder settings and sensitivity analyses</summary>

[Ridge regression](../src/ndsp/decoders/ridge.py) and the [LSTM](../src/ndsp/decoders/lstm.py) used four overlapping frames spanning 350 ms. The [Kalman filter](../src/ndsp/decoders/kalman.py) propagated its velocity estimate forward within each recording period. We omitted the first six updates in each period to allow for integration and model history. The [study configuration](../configs/default.json) gives the fitting parameters.

For ridge regression and the Kalman filter, we clipped each feature at eight standard deviations above and below its training mean. We estimated both limits from the training data and applied them throughout the session. Filtering and decoder history restarted at each split boundary.

The [supplementary analyses](../src/ndsp/statistics.py) include alternative session subsets and a relative accuracy criterion of 95% of a positive reference score.

For event recovery, we matched threshold crossings one to one on the same electrode within approximately 0.4 ms and calculated the F₁ score. For band power, we calculated the temporal correlation between reconstructed and original features on each electrode and averaged the correlations within each session before taking the median across sessions.

</details>
