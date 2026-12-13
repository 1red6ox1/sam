#!/usr/bin/env python3
import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="Speech Separation Seminar — IBM & IRM (Wang et al., 2014)",
    layout_file="layouts/present_speech_separation_slides.slides.json",
)


@app.cell
def _():
    from pathlib import Path
    import sys

    import marimo as mo
    import numpy as np

    _here = Path(__file__).resolve().parent
    if str(_here) not in sys.path:
        sys.path.insert(0, str(_here))

    import speech_separation_engine as sse

    engine = sse.SpeechSeparationEngine(enable_audio=True)
    TOTAL_SLIDES = 17

    _seq = {"n": 0}

    def next_seq() -> int:
        _seq["n"] += 1
        return _seq["n"]

    get_bank_rev, set_bank_rev = mo.state(0)
    get_shared_preset, set_shared_preset = mo.state(
        (
            engine.target_names[engine.sel_target_idx],
            engine.noise_names[engine.sel_noise_idx],
            float(engine.shared_gain_db),
            0,
        )
    )
    get_ft_state, set_ft_state = mo.state(
        (
            [True, True, True, False, False],
            450.0,
            0,
        )
    )
    get_stft_state, set_stft_state = mo.state(
        (
            [False, False, False, True, False],
            "paper",
            0,
        )
    )
    get_ui_bump, set_ui_bump = mo.state(0)

    def bump_ui() -> None:
        set_ui_bump(next_seq())

    def speech_peak_freq_hz() -> float:
        l_sp = engine.cont_lengths[3]
        sp_sig = engine.basis_cont[:l_sp, 3]
        spec = np.abs(np.fft.rfft(sp_sig, n=engine.nfft1))
        band = (engine.f_axis1 >= 80.0) & (engine.f_axis1 <= 1200.0)
        if np.any(band):
            band_freqs = engine.f_axis1[band]
            return float(round(float(band_freqs[int(np.argmax(spec[band]))])))
        return 250.0

    def inline_audio(sig, normalize: bool = False):
        arr = np.asarray(sig, dtype=np.float64).ravel()
        if arr.size == 0:
            arr = np.zeros(160, dtype=np.float64)
        if normalize:
            pk = float(np.max(np.abs(arr)))
            if pk > 1e-9:
                arr = 0.85 * arr / pk
        arr = np.clip(arr, -1.0, 1.0)
        return mo.audio(
            arr,
            rate=engine.fs,
            normalize=False,
            style={"height": "30px", "width": "155px"},
        )

    def slide_frame(section: str, slide_num: int, content):
        header = mo.Html(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                        border-bottom:1px solid #d8dee9;padding:2px 0 5px 0;margin-bottom:6px;
                        font-size:0.82rem;color:#4c566a;letter-spacing:0.03em;">
                <span style="font-weight:600;text-transform:uppercase;">{section}</span>
                <span style="font-weight:600;font-variant-numeric:tabular-nums;">{slide_num} / {TOTAL_SLIDES}</span>
            </div>
            """
        )
        return mo.vstack([header, content], gap=0.25)

    return (
        Path,
        TOTAL_SLIDES,
        bump_ui,
        engine,
        get_bank_rev,
        get_ft_state,
        get_shared_preset,
        get_stft_state,
        get_ui_bump,
        inline_audio,
        mo,
        next_seq,
        np,
        set_bank_rev,
        set_ft_state,
        set_shared_preset,
        set_stft_state,
        slide_frame,
        speech_peak_freq_hz,
        sse,
    )


@app.cell
def _(
    bump_ui,
    engine,
    mo,
    next_seq,
    set_bank_rev,
    set_shared_preset,
):
    def _on_rescan_devices(_: object) -> None:
        engine.refresh_audio_devices()
        set_bank_rev(next_seq())

    btn_refresh_devices = mo.ui.button(
        label="↻ Rescan Audio",
        on_click=_on_rescan_devices,
    )
    btn_stop_all = mo.ui.button(
        label="■ Stop Audio",
        kind="danger",
        on_click=lambda _: (engine.stop_all_activity(), bump_ui()),
    )

    def _apply_snr(desired_snr_db: float) -> None:
        new_gain = engine.compute_snr_preset_gain_db(desired_snr_db)
        set_shared_preset(
            (
                engine.target_names[engine.sel_target_idx],
                engine.noise_names[engine.sel_noise_idx],
                round(new_gain, 1),
                next_seq(),
            )
        )

    def _apply_max_noise(_: object) -> None:
        set_shared_preset(
            (
                engine.target_names[engine.sel_target_idx],
                engine.noise_names[engine.sel_noise_idx],
                18.0,
                next_seq(),
            )
        )

    btn_snr_p5 = mo.ui.button(
        label="+5 dB",
        on_click=lambda _: _apply_snr(5.0),
    )
    btn_snr_0 = mo.ui.button(
        label="0 dB",
        on_click=lambda _: _apply_snr(0.0),
    )
    btn_snr_m5 = mo.ui.button(
        label="-5 dB",
        on_click=lambda _: _apply_snr(-5.0),
    )
    btn_snr_max = mo.ui.button(
        label="Max Noise (+18 dB)",
        kind="warn",
        on_click=_apply_max_noise,
    )

    return (
        btn_refresh_devices,
        btn_snr_0,
        btn_snr_m5,
        btn_snr_max,
        btn_snr_p5,
        btn_stop_all,
    )


@app.cell
def _(
    engine,
    get_bank_rev,
    get_shared_preset,
    mo,
):
    _ = get_bank_rev()
    _preset_t, _preset_n, _preset_gain, _ = get_shared_preset()

    _in_opts = {"System Default Mic": -1}
    for _d in engine.in_devices:
        _in_opts[f"[{_d.id}] {_d.name}"] = _d.id
    _cur_in_key = next(
        (_k for _k, _v in _in_opts.items() if _v == engine.sel_in),
        "System Default Mic",
    )

    _out_opts = {"System Default Out (macOS / Zoom)": -1}
    for _d in engine.out_devices:
        _out_opts[f"[{_d.id}] {_d.name}"] = _d.id
    _cur_out_key = next(
        (_k for _k, _v in _out_opts.items() if _v == engine.sel_out),
        "System Default Out (macOS / Zoom)",
    )

    in_device_menu = mo.ui.dropdown(
        options=_in_opts,
        value=_cur_in_key,
        label="Mic",
    )
    out_device_menu = mo.ui.dropdown(
        options=_out_opts,
        value=_cur_out_key,
        label="Out",
    )
    _zoom_dev = engine._find_zoom_output_device()
    _zoom_lbl = (
        f"+ Share to Zoom ([{_zoom_dev.id}])" if _zoom_dev is not None else "+ Share to Zoom"
    )
    cb_zoom_share = mo.ui.checkbox(
        value=bool(engine.zoom_share_enabled),
        label=_zoom_lbl,
    )

    _t_val = (
        _preset_t
        if _preset_t in engine.target_names
        else engine.target_names[engine.sel_target_idx]
    )
    _n_val = (
        _preset_n
        if _preset_n in engine.noise_names
        else engine.noise_names[engine.sel_noise_idx]
    )

    shared_target_menu = mo.ui.dropdown(
        options=list(engine.target_names),
        value=_t_val,
        label="Source",
    )
    shared_noise_menu = mo.ui.dropdown(
        options=list(engine.noise_names),
        value=_n_val,
        label="Noise",
    )
    shared_gain_slider = mo.ui.slider(
        start=-18.0,
        stop=18.0,
        step=0.1,
        value=round(float(_preset_gain), 1),
        label="Noise Gain (dB)",
        show_value=True,
    )

    return (
        cb_zoom_share,
        in_device_menu,
        out_device_menu,
        shared_gain_slider,
        shared_noise_menu,
        shared_target_menu,
    )


@app.cell
def _(
    btn_snr_0,
    btn_snr_m5,
    btn_snr_max,
    btn_snr_p5,
    cb_zoom_share,
    engine,
    in_device_menu,
    mo,
    out_device_menu,
    shared_gain_slider,
    shared_noise_menu,
    shared_target_menu,
):
    engine.set_audio_devices(
        int(in_device_menu.value),
        int(out_device_menu.value),
        bool(cb_zoom_share.value),
    )
    engine.set_shared_selection(
        target_name=str(shared_target_menu.value),
        noise_name=str(shared_noise_menu.value),
        gain_db=float(shared_gain_slider.value),
    )

    shared_state_token = (
        str(shared_target_menu.value),
        str(shared_noise_menu.value),
        float(shared_gain_slider.value),
        float(engine.speech_dur),
        int(in_device_menu.value),
        int(out_device_menu.value),
        bool(cb_zoom_share.value),
    )

    def render_mixture_controls():
        return mo.hstack(
            [
                shared_target_menu,
                shared_noise_menu,
                shared_gain_slider,
                mo.hstack(
                    [mo.md("**Presets:**"), btn_snr_p5, btn_snr_0, btn_snr_m5, btn_snr_max],
                    align="center",
                    gap=0.35,
                ),
            ],
            justify="space-between",
            align="center",
            wrap=True,
        )

    return render_mixture_controls, shared_state_token


@app.cell
def _(
    bump_ui,
    engine,
    mo,
    next_seq,
    set_ft_state,
    speech_peak_freq_hz,
):
    btn_ft_150 = mo.ui.button(
        label="150 Hz",
        on_click=lambda _: set_ft_state(([True, False, False, False, False], 150.0, next_seq())),
    )
    btn_ft_450 = mo.ui.button(
        label="450 Hz",
        on_click=lambda _: set_ft_state(([False, True, False, False, False], 450.0, next_seq())),
    )
    btn_ft_850 = mo.ui.button(
        label="850 Hz",
        on_click=lambda _: set_ft_state(([False, False, True, False, False], 850.0, next_seq())),
    )
    btn_ft_chord = mo.ui.button(
        label="3-Tone Mix",
        on_click=lambda _: set_ft_state(([True, True, True, False, False], 450.0, next_seq())),
    )
    btn_ft_speech = mo.ui.button(
        label="Speech",
        on_click=lambda _: set_ft_state(
            ([False, False, False, True, False], speech_peak_freq_hz(), next_seq())
        ),
    )
    btn_play_1a = mo.ui.button(
        label="▶ Play Signal",
        on_click=lambda _: (
            engine.play_normalized_signal(
                engine.sig_row1_curr[: engine.active_len_row1],
                highlight=("1a", "sig"),
            ),
            bump_ui(),
        ),
    )

    return (
        btn_ft_150,
        btn_ft_450,
        btn_ft_850,
        btn_ft_chord,
        btn_ft_speech,
        btn_play_1a,
    )


@app.cell
def _(get_ft_state, mo):
    ft_active_mask, _ft_probe, _ft_seq = get_ft_state()
    probe_slider = mo.ui.slider(
        start=50,
        stop=1200,
        step=1,
        value=int(round(float(_ft_probe))),
        label="Probe Freq f_probe (Hz)",
        show_value=True,
    )
    return ft_active_mask, probe_slider


@app.cell
def _(
    bump_ui,
    engine,
    mo,
    next_seq,
    set_stft_state,
):
    btn_stft_win_period = mo.ui.button(
        label="1 Sine Period",
        on_click=lambda _: set_stft_state(lambda prev: (prev[0], "period", next_seq())),
    )
    btn_stft_win_paper = mo.ui.button(
        label="Paper Default (20 ms)",
        on_click=lambda _: set_stft_state(lambda prev: (prev[0], "paper", next_seq())),
    )
    btn_stft_win_full = mo.ui.button(
        label="Full Clip (Centered)",
        on_click=lambda _: set_stft_state(lambda prev: (prev[0], "full", next_seq())),
    )

    btn_stft_150 = mo.ui.button(
        label="150 Hz",
        on_click=lambda _: set_stft_state(
            lambda prev: ([True, False, False, False, False], prev[1], next_seq())
        ),
    )
    btn_stft_450 = mo.ui.button(
        label="450 Hz",
        on_click=lambda _: set_stft_state(
            lambda prev: ([False, True, False, False, False], prev[1], next_seq())
        ),
    )
    btn_stft_850 = mo.ui.button(
        label="850 Hz",
        on_click=lambda _: set_stft_state(
            lambda prev: ([False, False, True, False, False], prev[1], next_seq())
        ),
    )
    btn_stft_chord = mo.ui.button(
        label="3-Tone Mix",
        on_click=lambda _: set_stft_state(
            lambda prev: ([True, True, True, False, False], prev[1], next_seq())
        ),
    )
    btn_stft_speech = mo.ui.button(
        label="Speech",
        on_click=lambda _: set_stft_state(
            lambda prev: ([False, False, False, True, False], prev[1], next_seq())
        ),
    )
    btn_play_sig2 = mo.ui.button(
        label="▶ Play Signal",
        on_click=lambda _: (
            engine.play_normalized_signal(engine.sig_part2_curr, highlight=("2", "sig")),
            bump_ui(),
        ),
    )

    return (
        btn_play_sig2,
        btn_stft_150,
        btn_stft_450,
        btn_stft_850,
        btn_stft_chord,
        btn_stft_speech,
        btn_stft_win_full,
        btn_stft_win_paper,
        btn_stft_win_period,
    )


@app.cell
def _(bump_ui, engine, mo):
    threshold_slider = mo.ui.slider(
        start=-12.0,
        stop=12.0,
        step=0.1,
        value=float(engine.ibm_lc_db),
        label="IBM Threshold LC (dB)",
        show_value=True,
    )
    beta_slider = mo.ui.slider(
        start=0.10,
        stop=1.50,
        step=0.05,
        value=float(engine.irm_beta),
        label="IRM Exponent β",
        show_value=True,
    )

    _play_mode_opts = {
        "De-noised (kept)": 3,
        "Filtered-out (removed)": 4,
        "Mic input (clean)": 1,
        "Injected noise": 5,
        "Noisy mixture": 2,
    }
    btn_start_mic = mo.ui.button(
        label="▶ Start Mic",
        kind="success",
        on_click=lambda _: (engine.start_mic_demo(), bump_ui()),
    )
    btn_stop_mic = mo.ui.button(
        label="■ Stop",
        kind="danger",
        on_click=lambda _: (engine.stop_mic_demo(), bump_ui()),
    )
    mic_mask_menu = mo.ui.dropdown(
        options=["Ideal Binary Mask (IBM)", "Ideal Ratio Mask (IRM)"],
        value=engine._live_mask_text,
        label="Mask",
    )
    _mic_n_idx = max(0, min(engine._live_noise_idx, len(engine.noise_names) - 1))
    mic_noise_menu = mo.ui.dropdown(
        options=list(engine.noise_names),
        value=engine.noise_names[_mic_n_idx],
        label="Noise",
    )
    mic_play_menu = mo.ui.dropdown(
        options=_play_mode_opts,
        value="De-noised (kept)",
        label="Output",
    )
    mic_noise_slider = mo.ui.slider(
        start=-60.0,
        stop=-10.0,
        step=0.5,
        value=float(engine._live_noise_db),
        label="Noise level (dBFS)",
        show_value=True,
    )
    mic_live_refresh = mo.ui.refresh(
        options=["1s", "2s", "5s"],
        label="Refresh",
    )

    return (
        beta_slider,
        btn_start_mic,
        btn_stop_mic,
        mic_live_refresh,
        mic_mask_menu,
        mic_noise_menu,
        mic_noise_slider,
        mic_play_menu,
        threshold_slider,
    )


@app.cell
def _(mo, slide_frame):
    slide_1_title = slide_frame(
        "Introduction",
        1,
        mo.md(
            """
            # Supervised Speech Separation via Time-Frequency Masking
            ### From Fourier Analysis to Ideal Binary & Ratio Masks (IBM & IRM)

            - **Topic:** Understanding single-channel speech separation in the time-frequency domain<sup>1</sup>
            - **Focus:** Signal-processing foundations and ideal masking targets (**IBM** & **IRM**)
            - **Primary Reference:**
              - <sup>1</sup> Y. Wang, A. Narayanan, & D. Wang (2014), *"On Training Targets for Supervised Speech Separation,"* IEEE/ACM TASLP, 22(12), 1849–1858
            """
        ),
    )
    slide_1_title
    return (slide_1_title,)


@app.cell
def _(mo, slide_frame):
    slide_2_motivation = slide_frame(
        "Motivation & Scope",
        2,
        mo.md(
            """
            ## Motivation: The Cocktail Party Problem

            - Humans effortlessly focus on one speaker in a noisy room — machines struggle with this **cocktail party problem**<sup>1</sup>
            - **Monaural additive mixture model** (single microphone)<sup>2</sup>:
              $$x(t) = s(t) + n(t)$$
              where $s(t)$ is target speech and $n(t)$ is interfering noise
            - **Why it is hard:**
              - 1 observed signal, $\\ge 2$ unknown sources (underdetermined)
              - Speech and noise overlap continuously in time
            - **Applications:** Hearing aids, teleconferencing, robust speech recognition (ASR)<sup>2</sup>

            ---
            <small>
            <sup>1</sup> E. C. Cherry (1953), <em>Some experiments on the recognition of speech, with one and with two ears</em>, JASA 25(5), 975–979.<br/>
            <sup>2</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), <em>On Training Targets for Supervised Speech Separation</em>, IEEE/ACM TASLP 22(12), Sec. I–II.
            </small>
            """
        ),
    )
    slide_2_motivation
    return (slide_2_motivation,)


@app.cell
def _(mo, slide_frame):
    slide_3_scope = slide_frame(
        "Motivation & Scope",
        3,
        mo.md(
            """
            ## Scope & The Oracle Assumption

            - **What we focus on:** The signal-processing foundations (**FT → STFT → T-F Masking**) and the **training targets** (**IBM** and **IRM**) studied by Wang et al. (2014)<sup>1</sup>
            - **Out of scope:** Neural network architecture, acoustic feature engineering, and supervised training optimization<sup>1</sup>
            - **Implication for our demonstrations — Oracle Setting:**
              - Our interactive examples assume clean speech $s(t)$ and noise $n(t)$ are **known a priori**
              - Computing a mask with known $s(t)$ and $n(t)$ is not a standalone separation system — it defines the **ideal training target** and **theoretical performance upper bound**
              - In a deployed system, a trained DNN predicts this mask from the noisy mixture $x(t)$ alone<sup>1</sup>

            ---
            <small>
            <sup>1</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. I–III.
            </small>
            """
        ),
    )
    slide_3_scope
    return (slide_3_scope,)


@app.cell
def _(mo, slide_frame):
    slide_4_roadmap = slide_frame(
        "Motivation & Scope",
        4,
        mo.md(
            """
            ## Presentation Roadmap

            1. **Fourier Transform (FT)** — Decomposing a waveform into its frequency components
            2. **Short-Time Fourier Transform (STFT)** — Recovering *when* frequencies occur via a sliding window
            3. **Time-Frequency Masking** — The general separation technique (and what a supervised DNN is trained to predict)
            4. **Two Masking Instances:**
               - **Ideal Binary Mask (IBM)** — Hard keep/remove decisions ($\\in \\{0, 1\\}$)
               - **Ideal Ratio Mask (IRM)** — Smooth continuous attenuation ($\\in [0, 1]$)
            5. **Empirical Findings & Live Demo** — Comparing IBM and IRM on paper benchmarks and our own extreme-noise demo
            """
        ),
    )
    slide_4_roadmap
    return (slide_4_roadmap,)


@app.cell
def _(mo, slide_frame):
    slide_5_ft = slide_frame(
        "Fourier Analysis",
        5,
        mo.md(
            """
            ## The Fourier Transform (FT): Seeing Frequencies

            - **Core idea:** Project $x(t)$ onto complex exponentials to measure how much energy is present at each frequency $f$<sup>1</sup>:
              $$X(f) = \\int_{-\\infty}^{\\infty} x(t)\\, e^{-j 2\\pi f t}\\, dt$$
            - **Relation to $\\cos$ and $\\sin$ (Euler's formula)**<sup>1</sup>:
              $$e^{-j 2\\pi f t} = \\cos(2\\pi f t) - j\\sin(2\\pi f t)$$
              The FT correlates $x(t)$ with cosine (real part) and sine (imaginary part) probe waves at frequency $f$
            - **Intuition:**
              - **Match:** Signal and probe oscillate together $\\to$ large net integral (spectral peak)
              - **Mismatch:** Positive and negative lobes cancel $\\to$ integral $\\approx 0$

            ---
            <small>
            <sup>1</sup> A. V. Oppenheim &amp; R. W. Schafer (2010), <em>Discrete-Time Signal Processing</em> (3rd ed.), Prentice Hall, Ch. 2.
            </small>
            """
        ),
    )
    slide_5_ft
    return (slide_5_ft,)


@app.cell
def _(
    btn_ft_150,
    btn_ft_450,
    btn_ft_850,
    btn_ft_chord,
    btn_ft_speech,
    btn_play_1a,
    engine,
    ft_active_mask,
    get_ui_bump,
    inline_audio,
    mo,
    probe_slider,
    shared_state_token,
    slide_frame,
):
    _ = (shared_state_token, get_ui_bump())
    engine.compute_ft_signals(
        ft_active_mask,
        float(probe_slider.value),
        engine.shift_times_sec,
        False,
    )
    fig_1a = engine.render_slide_1a()
    _sig_1a = engine.sig_row1_curr[: engine.active_len_row1]

    _controls_1a = mo.hstack(
        [
            mo.hstack(
                [probe_slider, btn_play_1a, inline_audio(_sig_1a, normalize=True)],
                align="center",
                gap=0.45,
            ),
            mo.hstack(
                [
                    mo.md("**Display & Match:**"),
                    btn_ft_150,
                    btn_ft_450,
                    btn_ft_850,
                    btn_ft_chord,
                    btn_ft_speech,
                ],
                align="center",
                gap=0.35,
            ),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    slide_6_ft_demo = slide_frame(
        "Fourier Analysis",
        6,
        mo.vstack(
            [
                mo.md("### Demo: FT Superposition & Frequency Probing"),
                _controls_1a,
                fig_1a,
            ],
            gap=0.3,
        ),
    )
    slide_6_ft_demo
    return (slide_6_ft_demo,)


@app.cell
def _(mo, slide_frame):
    slide_7_ft_limits = slide_frame(
        "Time-Frequency Representation",
        7,
        mo.md(
            """
            ## Why Global FT Fails for Speech

            - Speech is **non-stationary**: pitch, formants, and consonants evolve over tens of milliseconds<sup>1</sup>
            - The global FT integrates over the **entire** duration, averaging away time localization<sup>2</sup>
            - **Time-shift invariance of magnitude**<sup>2</sup>:
              $$x(t - t_0) \\;\\xrightarrow{\\mathcal{F}}\\; e^{-j 2\\pi f t_0} X(f) \\quad \\Longrightarrow \\quad |X_{\\text{shifted}}(f)| = |X(f)|$$
            - **Consequence:** Global $|X(f)|$ tells us *which* frequencies occurred, but not **when** — making it impossible to separate speech and noise that alternate or shift over time

            ---
            <small>
            <sup>1</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. III-A.<br/>
            <sup>2</sup> A. V. Oppenheim &amp; R. W. Schafer (2010), <em>Discrete-Time Signal Processing</em> (3rd ed.), Ch. 2 &amp; Ch. 10.
            </small>
            """
        ),
    )
    slide_7_ft_limits
    return (slide_7_ft_limits,)


@app.cell
def _(mo, slide_frame):
    slide_8_stft = slide_frame(
        "Time-Frequency Representation",
        8,
        mo.md(
            """
            ## Short-Time Fourier Transform (STFT)

            - **Solution:** Multiply $x[m]$ by a sliding Hann window $w[m - nH]$ and take the local DFT per frame<sup>1,2</sup>:
              $$X(k, n) = \\sum_{m} x[m]\\, w[m - nH]\\, e^{-j 2\\pi k m / N}$$
            - **Linearity in the T-F grid:** Each time-frequency bin $(k, n)$ decomposes additively<sup>3</sup>:
              $$X(k, n) = S(k, n) + N(k, n)$$
            - **Time-frequency resolution trade-off**<sup>1</sup>:
              - Short window $\\to$ sharp time resolution, blurry frequency
              - Long window $\\to$ sharp frequency resolution, blurry time
              - Speech sweet spot: **$20\\text{ ms}$ window**, $10\\text{ ms}$ shift (Wang et al., 2014)<sup>3</sup>

            ---
            <small>
            <sup>1</sup> A. V. Oppenheim &amp; R. W. Schafer (2010), Ch. 10.3.<br/>
            <sup>2</sup> J. B. Allen (1977), <em>Short term spectral analysis, synthesis, and modification by DFT</em>, IEEE TASSP 25(3), 235–238.<br/>
            <sup>3</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. III-A.
            </small>
            """
        ),
    )
    slide_8_stft
    return (slide_8_stft,)


@app.cell
def _(
    btn_play_sig2,
    btn_stft_150,
    btn_stft_450,
    btn_stft_850,
    btn_stft_chord,
    btn_stft_speech,
    btn_stft_win_full,
    btn_stft_win_paper,
    btn_stft_win_period,
    engine,
    get_stft_state,
    get_ui_bump,
    inline_audio,
    mo,
    shared_state_token,
    slide_frame,
):
    _ = (shared_state_token, get_ui_bump())
    _stft_mask, _win_mode, _ = get_stft_state()

    _max_ms = float(engine.get_stft_max_win_ms(_stft_mask, False))
    _dur_sec = _max_ms / 1000.0

    if _win_mode == "period":
        if _stft_mask == [True, False, False, False, False]:
            _win_ms = 1000.0 / 150.0
        elif _stft_mask == [False, True, False, False, False]:
            _win_ms = 1000.0 / 450.0
        elif _stft_mask == [False, False, True, False, False]:
            _win_ms = 1000.0 / 850.0
        else:
            _win_ms = 1000.0 / 150.0
        _tau_sec = 0.5 * _dur_sec
    elif _win_mode == "full":
        _win_ms = _max_ms
        _tau_sec = 0.5 * _dur_sec
    else:
        _win_ms = 20.0
        _tau_sec = 0.5 * _dur_sec

    engine.recompute_part2_stft(
        mask2=_stft_mask,
        use_shifted=False,
        win_ms=_win_ms,
        tau_sec=_tau_sec,
    )
    fig_2, info_2 = engine.render_slide_2()

    _row_controls_2 = mo.hstack(
        [
            mo.hstack(
                [
                    mo.md("**Window:**"),
                    btn_stft_win_period,
                    btn_stft_win_paper,
                    btn_stft_win_full,
                ],
                align="center",
                gap=0.35,
            ),
            mo.hstack(
                [
                    mo.md("**Signal:**"),
                    btn_stft_150,
                    btn_stft_450,
                    btn_stft_850,
                    btn_stft_chord,
                    btn_stft_speech,
                ],
                align="center",
                gap=0.35,
            ),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    _row_status_2 = mo.hstack(
        [
            mo.hstack(
                [btn_play_sig2, inline_audio(engine.sig_part2_curr, normalize=True)],
                align="center",
                gap=0.4,
            ),
            mo.md(f"**{info_2}**"),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    slide_9_stft_demo = slide_frame(
        "Time-Frequency Representation",
        9,
        mo.vstack(
            [
                mo.md("### Demo: STFT Sliding Window & Time-Frequency Resolution"),
                _row_controls_2,
                _row_status_2,
                fig_2,
            ],
            gap=0.25,
        ),
    )
    slide_9_stft_demo
    return (slide_9_stft_demo,)


@app.cell
def _(mo, slide_frame):
    slide_10_masking = slide_frame(
        "Time-Frequency Masking",
        10,
        mo.md(
            """
            ## Time-Frequency Masking & Supervised Separation

            - **Masking as a general technique**<sup>1,2</sup>: Weight each noisy T-F bin $X(k,n)$ by a mask $M(k,n)$:
              $$\\hat{S}(k, n) = M(k, n) \\cdot X(k, n)$$
              **IBM** and **IRM** are two specific instances of $M(k,n)$
            - **Waveform resynthesis:** Apply inverse STFT (overlap-add) using masked magnitude $|\\hat{S}(k,n)|$ and **mixture phase** $\\angle X(k,n)$<sup>2</sup>
            - **Bridge to practical separation (Supervised Learning)**<sup>2</sup>:
              - During **training**, clean $S$ and $N$ are available $\\to$ compute the ideal mask $M(k,n)$ as ground-truth target
              - A **neural network** is trained to predict $\\hat{M}(k,n)$ from mixture acoustic features alone, enabling real-world (non-oracle) separation

            ---
            <small>
            <sup>1</sup> D. Wang &amp; G. J. Brown, Eds. (2006), <em>Computational Auditory Scene Analysis</em>, Wiley-IEEE Press.<br/>
            <sup>2</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. I–II.
            </small>
            """
        ),
    )
    slide_10_masking
    return (slide_10_masking,)


@app.cell
def _(mo, slide_frame):
    slide_11_ibm = slide_frame(
        "Time-Frequency Masking",
        11,
        mo.md(
            """
            ## Ideal Binary Mask (IBM)

            - **Local SNR** in T-F bin $(k, n)$:
              $$\\mathrm{SNR}_{\\text{dB}}(k, n) = 10\\log_{10}\\!\\left(\\frac{|S(k, n)|^2}{|N(k, n)|^2}\\right)$$
            - **Definition** (Wang et al., 2014, Eq. 2)<sup>1,3</sup>:
              $$\\mathrm{IBM}(k, n) = \\begin{cases} 1, & \\mathrm{SNR}_{\\text{dB}}(k, n) \\ge \\mathrm{LC} \\\\ 0, & \\text{otherwise} \\end{cases}$$
              where $\\mathrm{LC}$ is the local criterion (typically $0\\text{ dB}$)
            - **Strengths & Trade-offs:**
              - Preserves the spectrotemporal speech pattern $\\to$ large **intelligibility** gains<sup>2</sup>
              - Hard $\\{0, 1\\}$ gating discards degree of dominance and introduces **musical noise** / dropout at low SNR<sup>3</sup>

            ---
            <small>
            <sup>1</sup> D. Wang (2005), <em>On ideal binary mask as the computational goal of auditory scene analysis</em>, in <em>Speech Separation by Humans and Machines</em>, pp. 181–197.<br/>
            <sup>2</sup> D. S. Brungart et al. (2006), JASA 120(6), 4007–4018.<br/>
            <sup>3</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. II-A (Eq. 2).
            </small>
            """
        ),
    )
    slide_11_ibm
    return (slide_11_ibm,)


@app.cell
def _(
    beta_slider,
    engine,
    get_ui_bump,
    inline_audio,
    mo,
    render_mixture_controls,
    shared_state_token,
    slide_frame,
    threshold_slider,
):
    _ = (shared_state_token, get_ui_bump())
    engine.recompute_mask_signals(
        lc_db=float(threshold_slider.value),
        beta=float(beta_slider.value),
    )
    fig_3a = engine.render_slide_3a()

    _ibm_row = mo.hstack(
        [
            threshold_slider,
            mo.md(f"**{engine.status_ibm_text}**"),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    _audio_3a = mo.hstack(
        [
            mo.hstack([mo.md("**Clean:**"), inline_audio(engine.t3_target)], align="center", gap=0.3),
            mo.hstack([mo.md("**Mixture:**"), inline_audio(engine.t3_mixture)], align="center", gap=0.3),
            mo.hstack([mo.md("**IBM Estimate:**"), inline_audio(engine.t3_est_ibm)], align="center", gap=0.3),
        ],
        justify="space-around",
        align="center",
        wrap=True,
    )

    slide_12_ibm_demo = slide_frame(
        "Time-Frequency Masking",
        12,
        mo.vstack(
            [
                mo.md("### Demo: Ideal Binary Mask (IBM)"),
                render_mixture_controls(),
                _ibm_row,
                fig_3a,
                _audio_3a,
            ],
            gap=0.25,
        ),
    )
    slide_12_ibm_demo
    return (slide_12_ibm_demo,)


@app.cell
def _(mo, slide_frame):
    slide_13_irm = slide_frame(
        "Time-Frequency Masking",
        13,
        mo.md(
            """
            ## Ideal Ratio Mask (IRM)

            - **Definition** (Wang et al., 2014, Eq. 3)<sup>1,3</sup>:
              $$\\mathrm{IRM}(k, n) = \\left(\\frac{|S(k, n)|^2}{|S(k, n)|^2 + |N(k, n)|^2}\\right)^{\\beta} = \\left(\\frac{\\mathrm{SNR}(k, n)}{\\mathrm{SNR}(k, n) + 1}\\right)^{\\beta}$$
            - **Connection to Wiener filtering**<sup>2,3</sup>:
              - $\\beta = 1$: classical power-ratio Wiener filter
              - $\\beta = 0.5$: $\\sqrt{\\text{Wiener}}$ (amplitude-domain optimal in Wang et al., 2014)<sup>3</sup>
            - **Why IRM improves over IBM:** Smooth gain $\\in [0, 1]$ attenuates noisy bins proportionally, reducing musical noise and retaining speech energy even at very low SNR<sup>3</sup>

            ---
            <small>
            <sup>1</sup> S. Srinivasan, N. Roman, &amp; D. Wang (2006), <em>Speech Communication</em> 48(11), 1486–1501.<br/>
            <sup>2</sup> J. S. Lim &amp; A. V. Oppenheim (1979), <em>Enhancement and bandwidth compression of noisy speech</em>, Proc. IEEE 67(12), 1586–1604.<br/>
            <sup>3</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. II-C (Eq. 3).
            </small>
            """
        ),
    )
    slide_13_irm
    return (slide_13_irm,)


@app.cell
def _(
    beta_slider,
    engine,
    get_ui_bump,
    inline_audio,
    mo,
    render_mixture_controls,
    shared_state_token,
    slide_frame,
    threshold_slider,
):
    _ = (shared_state_token, get_ui_bump())
    engine.recompute_mask_signals(
        lc_db=float(threshold_slider.value),
        beta=float(beta_slider.value),
    )
    fig_3b = engine.render_slide_3b()

    _irm_row = mo.hstack(
        [
            beta_slider,
            mo.md(f"**{engine.status_irm_text}**"),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    _audio_3b = mo.hstack(
        [
            mo.hstack([mo.md("**Clean:**"), inline_audio(engine.t3_target)], align="center", gap=0.3),
            mo.hstack([mo.md("**Mixture:**"), inline_audio(engine.t3_mixture)], align="center", gap=0.3),
            mo.hstack([mo.md("**IRM Estimate:**"), inline_audio(engine.t3_est_irm)], align="center", gap=0.3),
        ],
        justify="space-around",
        align="center",
        wrap=True,
    )

    slide_14_irm_demo = slide_frame(
        "Time-Frequency Masking",
        14,
        mo.vstack(
            [
                mo.md("### Demo: Ideal Ratio Mask (IRM)"),
                render_mixture_controls(),
                _irm_row,
                fig_3b,
                _audio_3b,
            ],
            gap=0.25,
        ),
    )
    slide_14_irm_demo
    return (slide_14_irm_demo,)


@app.cell
def _(mo, slide_frame):
    slide_15_results = slide_frame(
        "Results & Demo",
        15,
        mo.md(
            """
            ## Empirical Findings: Paper Benchmarks & Demo Evidence

            - **Wang et al. (2014) DNN study** (16 kHz TIMIT, 5 noises, 3-layer ReLU DNN)<sup>1</sup>:
              - Evaluated with **STOI** (intelligibility, $[0,1]$)<sup>2</sup>, **PESQ** (perceived quality)<sup>3</sup>, and **Target-based SNR**<sup>1</sup>
              - **Masking targets (IRM, FFT-MASK) outperform direct spectral targets (FFT-MAG, GF-POW)**; **IRM** gives the best overall STOI/PESQ balance<sup>1</sup>
            - **Our Demo Finding — Extreme Noise (`Max Noise (+18 dB)` preset, `Spoken target: separation`):**
              At maxed-out noise, **IBM (`LC=0`) zeroes out 91–99% of bins and loses intelligibility**, while **IRM (`β=0.5`) preserves intelligible speech** despite slightly *lower* clean-ref SNR<sup>1</sup>:

            | Condition (`+18 dB` Noise Gain) | Signal | Clean-Ref SNR | STOI<sup>2</sup> | PESQ (WB)<sup>3</sup> | Bins Kept / Mean Gain |
            |---|---|---:|---:|---:|---:|
            | **Babble** (In SNR `−13.9 dB`) | Mixture | `−13.9 dB` | `0.39` | `1.02` | — |
            | **Babble** (In SNR `−13.9 dB`) | **IBM** (`LC=0`) | `+3.0 dB` | `0.76` | `1.05` | `9.3%` bins |
            | **Babble** (In SNR `−13.9 dB`) | **IRM** (`β=0.5`) | `+2.1 dB` | **`0.91`** | **`1.50`** | `0.18` mean |
            | **SSN** (In SNR `−19.1 dB`) | **IBM** (`LC=0`) | `+0.8 dB` | `0.64` | `1.02` | `1.2%` bins |
            | **SSN** (In SNR `−19.1 dB`) | **IRM** (`β=0.5`) | `+0.5 dB` | **`0.91`** | **`1.26`** | `0.06` mean |

            *(Note: **Target-based SNR** measures DNN error against the ideal target<sup>1</sup> — so in our oracle demo it is $\\infty$; clean-ref SNR confirms Wang et al.'s observation that higher SNR does not guarantee higher intelligibility<sup>1</sup>.)*

            ---
            <small>
            <sup>1</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. III–IV.<br/>
            <sup>2</sup> C. H. Taal et al. (2011), <em>An algorithm for intelligibility prediction of time–frequency weighted noisy speech</em> (STOI), IEEE TASLP 19(7), 2125–2136.<br/>
            <sup>3</sup> A. W. Rix et al. (2001), <em>Perceptual evaluation of speech quality (PESQ)</em>, ICASSP, 749–752 (ITU-T P.862.2 wideband, 16 kHz).
            </small>
            """
        ),
    )
    slide_15_results
    return (slide_15_results,)


@app.cell
def _(
    btn_refresh_devices,
    btn_start_mic,
    btn_stop_all,
    btn_stop_mic,
    cb_zoom_share,
    engine,
    get_ui_bump,
    in_device_menu,
    mic_live_refresh,
    mic_mask_menu,
    mic_noise_menu,
    mic_noise_slider,
    mic_play_menu,
    mo,
    out_device_menu,
    shared_state_token,
    slide_frame,
    sse,
):
    _ = (shared_state_token, get_ui_bump(), mic_live_refresh.value)
    engine.sync_live_mic_params(
        mask_text=str(mic_mask_menu.value),
        noise_name=str(mic_noise_menu.value),
        play_mode=int(mic_play_menu.value),
        noise_db=float(mic_noise_slider.value),
        thresh_db=0.0,
        beta=0.50,
    )

    if engine._mic_stream is None and engine.mic_last_mixture.size == 0:
        _init_blk = sse.local_synth_speech(engine.block_duration, engine.fs)[
            : engine.block_length
        ]
        engine.process_mic_samples(_init_blk, play_output=False)

    fig_4, status_4 = engine.render_slide_4()

    _top_mic = mo.hstack(
        [
            mo.hstack([btn_start_mic, btn_stop_mic], gap=0.4),
            mic_mask_menu,
            mic_noise_menu,
            mic_noise_slider,
            mic_play_menu,
            mo.md(f"**{status_4}**"),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    _audio_io_panel = mo.accordion(
        {
            "Audio Device Settings": mo.hstack(
                [in_device_menu, out_device_menu, cb_zoom_share, btn_refresh_devices, btn_stop_all],
                align="center",
                gap=0.5,
                wrap=True,
            )
        }
    )

    slide_16_live_mic = slide_frame(
        "Results & Demo",
        16,
        mo.vstack(
            [
                mo.md("### Demo: Live Microphone (Real-Time IBM / IRM)"),
                _top_mic,
                fig_4,
                _audio_io_panel,
            ],
            gap=0.25,
        ),
    )
    slide_16_live_mic
    return (slide_16_live_mic,)


@app.cell
def _(mo, slide_frame):
    slide_17_outlook = slide_frame(
        "Outlook & Conclusion",
        17,
        mo.md(
            """
            ## Limitations, Future Work & Conclusion

            - **Limitations of real-valued ideal masks:**
              - **Oracle target:** Clean $S$ and $N$ are only available during supervised training<sup>1</sup>
              - **Mixture phase $\\angle X(k,n)$:** Real masks leave phase unaltered, capping speech quality at very low SNR<sup>1,2</sup>
            - **Future Work:**
              - **Complex Ratio Masking (cIRM):** Jointly enhances both magnitude and phase<sup>2</sup>
              - End-to-end time-domain and generative speech enhancement
            - **Key Takeaways:**
              1. **STFT** exposes local time-frequency structure that global FT hides
              2. **IBM** preserves dominant T-F patterns for intelligibility, but suffers hard-gating artifacts at low SNR<sup>1</sup>
              3. **IRM** ($\\beta = 0.5$) provides smooth attenuation, remains intelligible under extreme noise, and forms a strong DNN training target<sup>1</sup>

            ---
            <small>
            <sup>1</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. V.<br/>
            <sup>2</sup> D. S. Williamson, Y. Wang, &amp; D. Wang (2016), <em>Complex ratio masking for monaural speech separation</em>, IEEE/ACM TASLP 24(3), 483–492.
            </small>
            """
        ),
    )
    slide_17_outlook
    return (slide_17_outlook,)


if __name__ == "__main__":
    app.run()
