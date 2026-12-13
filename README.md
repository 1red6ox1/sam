# Speech Separation Seminar Slides (Marimo + Reveal.js)

Interactive Marimo slide deck port of the 7-tab seminar demonstration from `@486174a5-8ef5-40f8-9973-55ceece31324` for:
> **Y. Wang, A. Narayanan, and D. Wang, *"On Training Targets for Supervised Speech Separation,"* IEEE/ACM TASLP, vol. 22, no. 12, pp. 1849–1858, 2014.**

## Slides Included
1. **`0. Capture & Mix (Start Here)`** — 3 live recording slots (`Target Speech s(t)`, `Room Noise n(t)`, `Extra Sample`) supporting both direct PortAudio hardware microphone capture and browser microphone capture, session take `Save / Load / Clear`, shared `Sound / Noise / Gain / SNR (+5, 0, -5 dB)` controls, 3-panel mixture waveform preview, PortAudio + `ZoomAudioDevice` playback with subplot border highlighting, and inline HTML5 audio players.
2. **`1a. FT: Superposition & Probing`** — 5-component selector (`150 Hz`, `450 Hz`, `850 Hz`, `Sound`, `Noise`), interactive probe frequency `f_probe` slider (`50–1200 Hz`), `Match (450 Hz)` / `Mismatch (300 Hz)` / `Sound Only` / `Sound + Noise` presets, and 4-panel FT inner-product visualization.
3. **`1b. FT: Time-Shift Limitation`** — 5 component time-shift `t₀` sliders, `Align All (Chord)` / `Spread Out (Melody)` / `Sound Only` / `Sound + Noise` presets, and `Reverse Time x(-t)` toggle demonstrating global FT magnitude invariance (`max |Δ| ≈ 1e-17`).
4. **`2. Short-Time FT (STFT)`** — Sliding Hann window width (`4 ms` to full duration), `8 ms (Wideband)` / `32 ms (Speech)` / `128 ms (Narrowband)` / `Full (Global FT)` presets, window center `τ` slider + step controls, and 4-panel local STFT slice & spectrogram view.
5. **`3a. Ideal Binary Mask (IBM)`** — Interactive local-SNR threshold `LC (dB)` slider (`-12` to `+12 dB`), 4-panel spectrogram & binary mask view (`|S|`, `|X|`, `IBM ∈ {0,1}`, `|IBM · X|`), output SNR gain readout, and synchronized playback.
6. **`3b. Ideal Ratio Mask (IRM)`** — Interactive exponent `β` slider (`0.10` to `1.50`, `β = 0.5` √Wiener), 4-panel spectrogram & continuous ratio mask view (`|S|`, `|X|`, `IRM ∈ [0,1]`, `|IRM · X|`), IBM vs. IRM comparison, and the **Blind A/B Audience Quiz** (`New A/B Quiz`, `Play Mystery A`, `Play Mystery B`, `Reveal!`).
7. **`4. Live Microphone (IBM / IRM)`** — Low-latency real-time streaming overlap-add pipeline (`Start microphone`, `Stop`, `Simulate 0.75 s Block`), 4 latency presets (`~15 ms` to `~40 ms`), 5 output routing modes across the 6-panel decomposition (`1a. Mic Input`, `1b. Injected Noise`, `2a. Target Mask`, `2b. Noise Mask`, `3a. De-noised Kept`, `3b. Filtered-Out Removed`), and `ZoomAudioDevice` live stream mirroring.

## How to Present (Slide Deck Mode)
```bash
/Users/redox/Documents/uni/sam/speech_separation_marimo/.venv/bin/marimo run /Users/redox/Documents/uni/sam/speech_separation_marimo/present_speech_separation_slides.py
```
- Use **`Left` / `Right` Arrow Keys** to move between slides, or press **`F`** to enter full-screen Reveal.js slide mode.

## How to Edit in Marimo Notebook Editor
```bash
/Users/redox/Documents/uni/sam/speech_separation_marimo/.venv/bin/marimo edit /Users/redox/Documents/uni/sam/speech_separation_marimo/present_speech_separation_slides.py
```

## Run Headless Verification Self-Test
```bash
/Users/redox/Documents/uni/sam/speech_separation_marimo/.venv/bin/python /Users/redox/Documents/uni/sam/speech_separation_marimo/speech_separation_engine.py
```
