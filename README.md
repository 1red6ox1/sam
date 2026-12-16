# Speech Separation Seminar Slides (Marimo + Reveal.js + WASM)

Interactive 18-slide seminar presentation built with Marimo and Reveal.js, with a standalone WebAssembly (Pyodide) build in `docs/index.html` for zero-setup GitHub Pages hosting.

Primary reference:
> **Y. Wang, A. Narayanan, and D. Wang, *"On Training Targets for Supervised Speech Separation,"* IEEE/ACM TASLP, vol. 22, no. 12, pp. 1849–1858, 2014.**

## 18-Slide Deck Structure

1. **Title** — Talk title and primary reference.
2. **Overview** — Topic, focus, and 5-step roadmap.
3. **Motivation** — The Cocktail Party Problem (Cherry, 1953) and monaural mixture model $x(t) = s(t) + n(t)$.
4. **Scope & Oracle Assumption** — Signal-processing foundations and ideal training targets (upper bound vs. supervised DNN prediction).
5. **The Fourier Transform (FT)** — Complex exponential projection and Euler's $\cos/\sin$ decomposition.
6. **Demo: FT Superposition & Frequency Probing** — Interactive component toggles (`150 Hz`, `450 Hz`, `850 Hz`, `Speech`), `Match` presets, `Probe (Hz)` slider, 4-panel plot, and browser HTML5 `▶ Play Signal`.
7. **Global FT Fails for Speech** — Non-stationarity and time-shift invariance of $|X(f)|$.
8. **Short-Time Fourier Transform (STFT)** — Sliding window $w[m - nH]$, time-frequency grid $(k,n)$, and linearity $X(k,n) = S(k,n) + N(k,n)$.
9. **STFT Time-Frequency Resolution Trade-Off** — Window length trade-off, Hann window, and $20\text{ ms}$ speech sweet spot.
10. **Demo: STFT Sliding Window & T-F Resolution** — `Window (ms)` & `Center τ (s)` sliders, presets (`1 Period (150 Hz)`, `Paper (20 ms)`, `Full Clip`), component toggles, 4-panel plot, and browser HTML5 `▶ Play Signal`.
11. **Time-Frequency Masking & Supervised Separation** — CASA masking, magnitude scaling with mixture phase $\angle X(k,n)$ + $\mathrm{iSTFT}$, and DNN training bridge.
12. **Ideal Binary Mask (IBM)** — Hard $\{0,1\}$ local-SNR threshold ($\mathrm{LC} = 0\text{ dB}$), intelligibility gains, and gating trade-offs.
13. **Demo: Ideal Binary Mask (IBM)** — Interactive 2×2 clickable spectrograms (`|S|`, `|X|`, `IBM`, `|IBM · X|` with click-to-play audio), `Threshold LC (dB)` slider, shared `Source` / `Noise` / `Noise Gain (dB)` controls, and `0 dB (Paper)` / `IBM Fails` presets.
14. **Ideal Ratio Mask (IRM)** — Continuous energy-ratio gain ($\beta = 0.5$) avoiding abrupt gating.
15. **Demo: Ideal Ratio Mask (IRM)** — Interactive 2×2 clickable spectrograms (`|S|`, `|X|`, `IRM`, `|IRM · X|` with click-to-play audio), `Exponent β` slider, and synced mixture controls/presets.
16. **Empirical Findings: Our Demo Evaluation** — Clean-Ref SNR, STOI, PESQ (WB), and mask activity table across `0 dB (Paper)`, Max Noise, and `IBM Fails`.
17. **Empirical Findings: Wang et al. (2014) DNN Study** — Comparison of 6 training targets across STOI, PESQ, and Target-based SNR.
18. **Limitations, Future Work & Conclusion** — Oracle assumption, mixture phase limit, Complex Ratio Masking (cIRM), and 3-point summary.

## Local Run & Edit

```bash
# Present locally in Reveal.js slide mode
./.venv/bin/marimo run present_speech_separation_slides.py

# Edit in Marimo notebook editor
./.venv/bin/marimo edit present_speech_separation_slides.py
```

- Use **`Left` / `Right` Arrow Keys** to navigate slides, or press **`F`** for fullscreen Reveal.js mode.

## Build Standalone WASM Presentation (`docs/index.html`)

To bundle `speech_separation_engine.py`, the 3 spoken speech targets, and trimmed 2 s 16 kHz NOISEX-92 clips into `docs/index.html` using Marimo's WASM exporter:

```bash
./.venv/bin/python build_wasm.py
```

Or rebuild, commit, and push to GitHub Pages in one command:

```bash
./update-presentation.zsh "Optional commit message"
```

Preview the exported static site locally before pushing:

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory docs
# Open http://127.0.0.1:8765/index.html
```

## Publish to GitHub Pages (Plug-and-Play Link)

1. Create a new repository on GitHub (without initializing a README/license).
   - **Visibility note:** On a free personal GitHub account, the repository must be **Public** to enable GitHub Pages. GitHub Pro / Student Developer Pack (and GitHub Team/Enterprise) also support **Private** repositories for GitHub Pages.
2. Add your GitHub remote and push `main`:
   ```bash
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
3. On GitHub, go to **Settings → Pages → Build and deployment**:
   - **Source:** `Deploy from a branch`
   - **Branch:** `main` and folder **`/docs`** → click **Save**
4. After GitHub finishes deploying (~1 min), share the resulting `https://<your-username>.github.io/<your-repo>/` URL — it runs interactively in any modern browser with no local Python installation required.
