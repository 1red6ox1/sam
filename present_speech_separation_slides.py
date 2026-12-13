#!/usr/bin/env python3
import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="Speech Separation Seminar Demos — Wang et al. (2014)",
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
    get_ft_preset, set_ft_preset = mo.state(
        (
            list(engine.ft_active_mask),
            float(engine.probe_freq_hz),
            list(engine.shift_times_sec),
            bool(engine.reverse_1b),
            0,
        )
    )
    get_stft_preset, set_stft_preset = mo.state(
        (
            list(engine.stft_active_mask),
            bool(engine.stft_use_shifted),
            float(engine.stft_win_ms),
            float(engine.stft_tau_sec),
            0,
        )
    )
    get_mic_mode_preset, set_mic_mode_preset = mo.state((int(engine._live_play_mode), 0))
    get_ui_bump, set_ui_bump = mo.state(0)

    def bump_ui() -> None:
        set_ui_bump(next_seq())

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
            style={"height": "28px", "width": "135px"},
        )

    return (
        Path,
        bump_ui,
        engine,
        get_bank_rev,
        get_ft_preset,
        get_mic_mode_preset,
        get_shared_preset,
        get_stft_preset,
        get_ui_bump,
        inline_audio,
        mo,
        next_seq,
        np,
        set_bank_rev,
        set_ft_preset,
        set_mic_mode_preset,
        set_shared_preset,
        set_stft_preset,
        sse,
    )


@app.cell
def _(
    bump_ui,
    engine,
    get_bank_rev,
    get_shared_preset,
    mo,
    next_seq,
    set_bank_rev,
    set_shared_preset,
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
        label="Sound",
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
        label="Gain (dB)",
        show_value=True,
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

    return (
        btn_refresh_devices,
        btn_snr_0,
        btn_snr_m5,
        btn_snr_p5,
        btn_stop_all,
        cb_zoom_share,
        in_device_menu,
        out_device_menu,
        shared_gain_slider,
        shared_noise_menu,
        shared_target_menu,
    )


@app.cell
def _(
    btn_refresh_devices,
    btn_snr_0,
    btn_snr_m5,
    btn_snr_p5,
    btn_stop_all,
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

    def render_top_bars(slide_title: str, include_shared_bar: bool = True):
        pair_txt = (
            f"**{slide_title}** &nbsp;|&nbsp; "
            f"Active Pair: `{shared_target_menu.value}` + `{shared_noise_menu.value}`"
        )
        header_row = mo.hstack(
            [
                mo.md(pair_txt),
                mo.hstack(
                    [
                        in_device_menu,
                        out_device_menu,
                        cb_zoom_share,
                        btn_refresh_devices,
                        btn_stop_all,
                    ],
                    justify="end",
                    gap=0.5,
                ),
            ],
            justify="space-between",
            align="center",
        )
        if not include_shared_bar:
            return header_row

        shared_row = mo.hstack(
            [
                shared_target_menu,
                shared_noise_menu,
                shared_gain_slider,
                mo.hstack(
                    [mo.md("**SNR Presets:**"), btn_snr_p5, btn_snr_0, btn_snr_m5],
                    align="center",
                    gap=0.4,
                ),
            ],
            justify="space-between",
            align="center",
            wrap=True,
        )
        return mo.vstack([header_row, shared_row], gap=0.35)

    return render_top_bars, shared_state_token


@app.cell
def _(
    bump_ui,
    engine,
    mo,
    next_seq,
    set_bank_rev,
    set_shared_preset,
):
    rec_dur_menu = mo.ui.dropdown(
        options={"2.5 s": 2.5, "3.0 s": 3.0, "4.0 s": 4.0},
        value="3.0 s",
        label="Capture Duration",
    )
    cb_rec_countdown = mo.ui.checkbox(value=True, label="3-2-1 Countdown")
    cb_rec_autotrim = mo.ui.checkbox(value=True, label="Auto-trim silence")
    browser_mic = mo.ui.microphone(label="Browser Mic (optional fallback)")

    def _sync_after_slot_change() -> None:
        set_bank_rev(next_seq())
        set_shared_preset(
            (
                engine.target_names[engine.sel_target_idx],
                engine.noise_names[engine.sel_noise_idx],
                round(float(engine.shared_gain_db), 1),
                next_seq(),
            )
        )
        bump_ui()

    def _rec_hw_slot(slot_key: str) -> None:
        engine.record_slot_from_hardware_mic(
            slot_key,
            dur_sec=float(rec_dur_menu.value),
            countdown=bool(cb_rec_countdown.value),
            auto_trim=bool(cb_rec_autotrim.value),
        )
        _sync_after_slot_change()

    def _inject_browser_slot(slot_key: str) -> None:
        val = browser_mic.value
        raw_bytes = val.getvalue() if hasattr(val, "getvalue") else b""
        if raw_bytes:
            engine.inject_recorded_bytes(
                slot_key, raw_bytes, auto_trim=bool(cb_rec_autotrim.value)
            )
            _sync_after_slot_change()
        else:
            engine.rec_status_text = (
                "Record a clip in the Browser Mic widget first, or use the ⏺ Hardware Mic buttons."
            )
            bump_ui()

    btn_rec_target = mo.ui.button(
        label="⏺ Rec Target Speech",
        on_click=lambda _: _rec_hw_slot("target"),
    )
    btn_use_browser_target = mo.ui.button(
        label="↙ Use Browser Mic → Slot 1",
        on_click=lambda _: _inject_browser_slot("target"),
    )
    btn_play_slot_target = mo.ui.button(
        label="▶ Slot 1",
        on_click=lambda _: (
            engine.play_signal(engine.recorded_slots["target"], highlight=("0", "target")),
            bump_ui(),
        ),
    )

    btn_rec_noise = mo.ui.button(
        label="⏺ Rec Room Noise",
        on_click=lambda _: _rec_hw_slot("noise"),
    )
    btn_use_browser_noise = mo.ui.button(
        label="↙ Use Browser Mic → Slot 2",
        on_click=lambda _: _inject_browser_slot("noise"),
    )
    btn_play_slot_noise = mo.ui.button(
        label="▶ Slot 2",
        on_click=lambda _: (
            engine.play_signal(engine.recorded_slots["noise"], highlight=("0", "noise")),
            bump_ui(),
        ),
    )

    btn_rec_extra = mo.ui.button(
        label="⏺ Rec Extra Sample",
        on_click=lambda _: _rec_hw_slot("extra"),
    )
    btn_use_browser_extra = mo.ui.button(
        label="↙ Use Browser Mic → Slot 3",
        on_click=lambda _: _inject_browser_slot("extra"),
    )
    btn_play_slot_extra = mo.ui.button(
        label="▶ Slot 3",
        on_click=lambda _: (engine.play_signal(engine.recorded_slots["extra"]), bump_ui()),
    )

    btn_save_take = mo.ui.button(
        label="💾 Save Take",
        on_click=lambda _: (engine.save_recorded_take(), bump_ui()),
    )
    btn_load_take = mo.ui.button(
        label="📂 Load Take",
        on_click=lambda _: (engine.load_recorded_take(), _sync_after_slot_change()),
    )
    btn_clear_recs = mo.ui.button(
        label="✕ Clear Recs",
        on_click=lambda _: (engine.clear_recorded_slots(), _sync_after_slot_change()),
    )

    btn_t0_play_clean = mo.ui.button(
        label="1. Play Clean Sound",
        on_click=lambda _: (
            engine.play_signal(engine.t3_target, highlight=("0", "target")),
            bump_ui(),
        ),
    )
    btn_t0_play_noise = mo.ui.button(
        label="2. Play Noise / Interferer",
        on_click=lambda _: (
            engine.play_signal(engine.t0_noise_clip, highlight=("0", "noise")),
            bump_ui(),
        ),
    )
    btn_t0_play_mix = mo.ui.button(
        label="3. Play Noisy Mixture",
        on_click=lambda _: (
            engine.play_signal(engine.t3_mixture, highlight=("0", "mix")),
            bump_ui(),
        ),
    )

    return (
        browser_mic,
        btn_clear_recs,
        btn_load_take,
        btn_play_slot_extra,
        btn_play_slot_noise,
        btn_play_slot_target,
        btn_rec_extra,
        btn_rec_noise,
        btn_rec_target,
        btn_save_take,
        btn_t0_play_clean,
        btn_t0_play_mix,
        btn_t0_play_noise,
        btn_use_browser_extra,
        btn_use_browser_noise,
        btn_use_browser_target,
        cb_rec_autotrim,
        cb_rec_countdown,
        rec_dur_menu,
    )


@app.cell
def _(
    bump_ui,
    engine,
    get_ft_preset,
    mo,
    next_seq,
    set_ft_preset,
    shared_state_token,
):
    _ = shared_state_token
    _ft_mask, _ft_probe, _ft_shifts, _ft_rev, _ = get_ft_preset()

    cb_ft_0 = mo.ui.checkbox(value=bool(_ft_mask[0]), label=engine.comp_names[0])
    cb_ft_1 = mo.ui.checkbox(value=bool(_ft_mask[1]), label=engine.comp_names[1])
    cb_ft_2 = mo.ui.checkbox(value=bool(_ft_mask[2]), label=engine.comp_names[2])
    cb_ft_3 = mo.ui.checkbox(value=bool(_ft_mask[3]), label=engine.comp_names[3])
    cb_ft_4 = mo.ui.checkbox(value=bool(_ft_mask[4]), label=engine.comp_names[4])

    probe_slider = mo.ui.slider(
        start=50,
        stop=1200,
        step=1,
        value=int(round(_ft_probe)),
        label="Probe Freq f_probe (Hz)",
        show_value=True,
    )

    def _trigger_1a_preset(mode: str) -> None:
        new_mask, new_probe = engine.apply_tab1a_preset(mode)
        set_ft_preset(
            (
                new_mask,
                new_probe,
                list(engine.shift_times_sec),
                bool(engine.reverse_1b),
                next_seq(),
            )
        )

    btn_1a_match = mo.ui.button(
        label="Match (450 Hz)",
        on_click=lambda _: _trigger_1a_preset("match"),
    )
    btn_1a_mismatch = mo.ui.button(
        label="Mismatch (300 Hz)",
        on_click=lambda _: _trigger_1a_preset("mismatch"),
    )
    btn_1a_sound = mo.ui.button(
        label="Sound Only",
        on_click=lambda _: _trigger_1a_preset("sound"),
    )
    btn_1a_mix = mo.ui.button(
        label="Sound + Noise",
        on_click=lambda _: _trigger_1a_preset("mixture"),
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

    def _trigger_1b_preset(mode: str) -> None:
        new_mask, new_shifts, new_rev = engine.apply_tab1b_preset(mode)
        set_ft_preset(
            (
                new_mask,
                float(engine.probe_freq_hz),
                new_shifts,
                new_rev,
                next_seq(),
            )
        )

    btn_1b_align = mo.ui.button(
        label="Align All (Chord)",
        on_click=lambda _: _trigger_1b_preset("align"),
    )
    btn_1b_spread = mo.ui.button(
        label="Spread Out (Melody)",
        on_click=lambda _: _trigger_1b_preset("spread"),
    )
    btn_1b_sound = mo.ui.button(
        label="Sound Only",
        on_click=lambda _: _trigger_1b_preset("sound"),
    )
    btn_1b_mix = mo.ui.button(
        label="Sound + Noise",
        on_click=lambda _: _trigger_1b_preset("mixture"),
    )
    cb_reverse_1b = mo.ui.checkbox(
        value=bool(_ft_rev),
        label="Reverse Time x(-t)",
    )
    btn_play_1b = mo.ui.button(
        label="▶ Play Shifted / Reversed Signal",
        on_click=lambda _: (
            engine.play_normalized_signal(engine.sig_row3_play, highlight=("1b", "sig")),
            bump_ui(),
        ),
    )

    _shift_labels = ["150 Hz t₀ (s)", "450 Hz t₀ (s)", "850 Hz t₀ (s)", "Sound t₀ (s)", "Noise t₀ (s)"]
    _max_s = [engine.max_shift_for_component(k) for k in range(5)]
    shift_slider_0 = mo.ui.slider(
        0.0, _max_s[0], step=0.01, value=min(float(_ft_shifts[0]), _max_s[0]), label=_shift_labels[0], show_value=True
    )
    shift_slider_1 = mo.ui.slider(
        0.0, _max_s[1], step=0.01, value=min(float(_ft_shifts[1]), _max_s[1]), label=_shift_labels[1], show_value=True
    )
    shift_slider_2 = mo.ui.slider(
        0.0, _max_s[2], step=0.01, value=min(float(_ft_shifts[2]), _max_s[2]), label=_shift_labels[2], show_value=True
    )
    shift_slider_3 = mo.ui.slider(
        0.0, _max_s[3], step=0.01, value=min(float(_ft_shifts[3]), _max_s[3]), label=_shift_labels[3], show_value=True
    )
    shift_slider_4 = mo.ui.slider(
        0.0, _max_s[4], step=0.01, value=min(float(_ft_shifts[4]), _max_s[4]), label=_shift_labels[4], show_value=True
    )

    return (
        btn_1a_match,
        btn_1a_mismatch,
        btn_1a_mix,
        btn_1a_sound,
        btn_1b_align,
        btn_1b_mix,
        btn_1b_sound,
        btn_1b_spread,
        btn_play_1a,
        btn_play_1b,
        cb_ft_0,
        cb_ft_1,
        cb_ft_2,
        cb_ft_3,
        cb_ft_4,
        cb_reverse_1b,
        probe_slider,
        shift_slider_0,
        shift_slider_1,
        shift_slider_2,
        shift_slider_3,
        shift_slider_4,
    )


@app.cell
def _(
    bump_ui,
    engine,
    get_stft_preset,
    mo,
    next_seq,
    set_stft_preset,
    shared_state_token,
):
    _ = shared_state_token
    _stft_mask, _stft_shifted, _stft_win, _stft_tau, _ = get_stft_preset()

    cb_stft_0 = mo.ui.checkbox(value=bool(_stft_mask[0]), label=engine.comp_names[0])
    cb_stft_1 = mo.ui.checkbox(value=bool(_stft_mask[1]), label=engine.comp_names[1])
    cb_stft_2 = mo.ui.checkbox(value=bool(_stft_mask[2]), label=engine.comp_names[2])
    cb_stft_3 = mo.ui.checkbox(value=bool(_stft_mask[3]), label=engine.comp_names[3])
    cb_stft_4 = mo.ui.checkbox(value=bool(_stft_mask[4]), label=engine.comp_names[4])
    cb_use_shifted = mo.ui.checkbox(
        value=bool(_stft_shifted),
        label="Use Tab 1b Time Shifts",
    )

    _max_win_ms = engine.get_stft_max_win_ms(_stft_mask, _stft_shifted)
    win_slider = mo.ui.slider(
        start=4,
        stop=_max_win_ms,
        step=1,
        value=min(max(4, int(round(_stft_win))), _max_win_ms),
        label="Window Width (ms)",
        show_value=True,
    )

    _max_tau = max(0.2, round(float(engine.dur_part2_curr), 2))
    time_slider = mo.ui.slider(
        start=0.0,
        stop=_max_tau,
        step=0.01,
        value=min(max(0.0, round(float(_stft_tau), 2)), _max_tau),
        label="Window Center τ (s)",
        show_value=True,
    )

    def _set_win_preset(target_ms: float | None) -> None:
        cur_max = engine.get_stft_max_win_ms(
            engine.stft_active_mask, engine.stft_use_shifted
        )
        new_w = float(cur_max if target_ms is None else min(target_ms, cur_max))
        set_stft_preset(
            (
                list(engine.stft_active_mask),
                bool(engine.stft_use_shifted),
                new_w,
                float(engine.stft_tau_sec),
                next_seq(),
            )
        )

    btn_win_8 = mo.ui.button(
        label="8 ms (Wideband)",
        on_click=lambda _: _set_win_preset(8.0),
    )
    btn_win_32 = mo.ui.button(
        label="32 ms (Speech)",
        on_click=lambda _: _set_win_preset(32.0),
    )
    btn_win_128 = mo.ui.button(
        label="128 ms (Narrowband)",
        on_click=lambda _: _set_win_preset(128.0),
    )
    btn_win_full = mo.ui.button(
        label="Full (Global FT)",
        on_click=lambda _: _set_win_preset(None),
    )

    def _step_tau(delta_sec: float) -> None:
        max_t = max(0.05, float(engine.dur_part2_curr))
        nxt = float(engine.stft_tau_sec) + delta_sec
        if nxt > max_t:
            nxt = 0.02
        elif nxt < 0.0:
            nxt = max_t
        set_stft_preset(
            (
                list(engine.stft_active_mask),
                bool(engine.stft_use_shifted),
                float(engine.stft_win_ms),
                round(nxt, 2),
                next_seq(),
            )
        )

    btn_tau_prev = mo.ui.button(
        label="◀ Step τ -80 ms",
        on_click=lambda _: _step_tau(-0.08),
    )
    btn_tau_next = mo.ui.button(
        label="Step τ +80 ms ▶",
        on_click=lambda _: _step_tau(0.08),
    )
    btn_play_sig2 = mo.ui.button(
        label="▶ Play Selected Signal",
        on_click=lambda _: (
            engine.play_normalized_signal(engine.sig_part2_curr, highlight=("2", "sig")),
            bump_ui(),
        ),
    )

    return (
        btn_play_sig2,
        btn_tau_next,
        btn_tau_prev,
        btn_win_128,
        btn_win_32,
        btn_win_8,
        btn_win_full,
        cb_stft_0,
        cb_stft_1,
        cb_stft_2,
        cb_stft_3,
        cb_stft_4,
        cb_use_shifted,
        time_slider,
        win_slider,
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
    btn_3a_play_clean = mo.ui.button(
        label="1. Play Clean Sound",
        on_click=lambda _: (
            engine.play_signal(engine.t3_target, highlight=("3a", "target")),
            bump_ui(),
        ),
    )
    btn_3a_play_mix = mo.ui.button(
        label="2. Play Noisy Mixture",
        on_click=lambda _: (
            engine.play_signal(engine.t3_mixture, highlight=("3a", "mix")),
            bump_ui(),
        ),
    )
    btn_3a_play_ibm = mo.ui.button(
        label="3. Play IBM Estimate (Binary)",
        on_click=lambda _: (
            engine.play_signal(engine.t3_est_ibm, highlight=("3a", "est")),
            bump_ui(),
        ),
    )

    beta_slider = mo.ui.slider(
        start=0.10,
        stop=1.50,
        step=0.05,
        value=float(engine.irm_beta),
        label="IRM Exponent β",
        show_value=True,
    )
    btn_3b_play_clean = mo.ui.button(
        label="1. Play Clean Sound",
        on_click=lambda _: (
            engine.play_signal(engine.t3_target, highlight=("3b", "target")),
            bump_ui(),
        ),
    )
    btn_3b_play_mix = mo.ui.button(
        label="2. Play Noisy Mixture",
        on_click=lambda _: (
            engine.play_signal(engine.t3_mixture, highlight=("3b", "mix")),
            bump_ui(),
        ),
    )
    btn_3b_play_ibm = mo.ui.button(
        label="3. Play IBM Estimate (Binary)",
        on_click=lambda _: (
            engine.play_signal(engine.t3_est_ibm, highlight=None),
            bump_ui(),
        ),
    )
    btn_3b_play_irm = mo.ui.button(
        label="4. Play IRM Estimate (Ratio)",
        on_click=lambda _: (
            engine.play_signal(engine.t3_est_irm, highlight=("3b", "est")),
            bump_ui(),
        ),
    )

    btn_quiz_new = mo.ui.button(
        label="🔀 New A/B Quiz",
        on_click=lambda _: (engine.reset_blind_quiz(reshuffle=True), bump_ui()),
    )
    btn_quiz_a = mo.ui.button(
        label="▶ Play Mystery A",
        on_click=lambda _: (engine.play_quiz_option(0), bump_ui()),
    )
    btn_quiz_b = mo.ui.button(
        label="▶ Play Mystery B",
        on_click=lambda _: (engine.play_quiz_option(1), bump_ui()),
    )
    btn_quiz_reveal = mo.ui.button(
        label="✨ Reveal!",
        on_click=lambda _: (engine.reveal_blind_quiz(), bump_ui()),
    )

    return (
        beta_slider,
        btn_3a_play_clean,
        btn_3a_play_ibm,
        btn_3a_play_mix,
        btn_3b_play_clean,
        btn_3b_play_ibm,
        btn_3b_play_irm,
        btn_3b_play_mix,
        btn_quiz_a,
        btn_quiz_b,
        btn_quiz_new,
        btn_quiz_reveal,
        threshold_slider,
    )


@app.cell
def _(
    bump_ui,
    engine,
    get_bank_rev,
    get_mic_mode_preset,
    mo,
    next_seq,
    set_mic_mode_preset,
    sse,
):
    _ = get_bank_rev()
    _mic_mode_val, _ = get_mic_mode_preset()

    _play_mode_opts = {
        "3a. De-noised mixture (kept)": 3,
        "3b. Filtered-out signal (removed)": 4,
        "1a. Microphone input (clean)": 1,
        "1b. Injected noise (interferer)": 5,
        "1a+1b. Noisy mixture (mic + noise)": 2,
    }
    _cur_mode_label = next(
        (_k for _k, _v in _play_mode_opts.items() if _v == _mic_mode_val),
        "3a. De-noised mixture (kept)",
    )

    btn_start_mic = mo.ui.button(
        label="▶ Start microphone",
        kind="success",
        on_click=lambda _: (engine.start_mic_demo(), bump_ui()),
    )
    btn_stop_mic = mo.ui.button(
        label="■ Stop",
        kind="danger",
        on_click=lambda _: (engine.stop_mic_demo(), bump_ui()),
    )

    def _run_sim_block(_: object) -> None:
        t_len = engine.target_lengths[engine.sel_target_idx]
        src_sig = engine.target_bank[engine.sel_target_idx][:t_len]
        blk = src_sig[: engine.block_length]
        if len(blk) < engine.block_length:
            blk = sse.local_synth_speech(engine.block_duration, engine.fs)[: engine.block_length]
        engine.process_mic_samples(blk, play_output=True)
        bump_ui()

    btn_sim_mic = mo.ui.button(
        label="⚡ Simulate 0.75 s Block",
        on_click=_run_sim_block,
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
        value=_cur_mode_label,
        label="Output",
    )
    _lat_labels = [p[0] for p in sse.LIVE_MIC_LATENCY_PRESETS]
    _cur_lat_label = next(
        (
            p[0]
            for p in sse.LIVE_MIC_LATENCY_PRESETS
            if (p[1], p[2], p[3]) == (engine.mic_win_len, engine.mic_hop, engine.mic_nfft)
        ),
        _lat_labels[sse.DEFAULT_MIC_LATENCY_INDEX],
    )
    mic_latency_menu = mo.ui.dropdown(
        options=_lat_labels,
        value=_cur_lat_label,
        label="Latency",
    )

    mic_noise_slider = mo.ui.slider(
        start=-60.0,
        stop=-10.0,
        step=0.5,
        value=float(engine._live_noise_db),
        label="Noise level (dBFS)",
        show_value=True,
    )
    mic_thresh_slider = mo.ui.slider(
        start=-12.0,
        stop=12.0,
        step=0.5,
        value=float(engine._live_thresh_db),
        label="IBM threshold (dB)",
        show_value=True,
    )
    mic_beta_slider = mo.ui.slider(
        start=0.10,
        stop=1.50,
        step=0.05,
        value=float(engine._live_beta),
        label="IRM β",
        show_value=True,
    )

    def _select_panel_mode(mode: int) -> None:
        engine.select_mic_output_mode(mode, play_if_stopped=True)
        set_mic_mode_preset((mode, next_seq()))
        bump_ui()

    btn_panel_1a = mo.ui.button(
        label="🔊 1a. Mic Input s(t)",
        on_click=lambda _: _select_panel_mode(1),
    )
    btn_panel_1b = mo.ui.button(
        label="🔊 1b. Injected Noise g·n(t)",
        on_click=lambda _: _select_panel_mode(5),
    )
    btn_panel_mix = mo.ui.button(
        label="🔊 1a+1b. Noisy Mixture",
        on_click=lambda _: _select_panel_mode(2),
    )
    btn_panel_3a = mo.ui.button(
        label="🔊 3a. De-noised ŝ(t) (Kept)",
        on_click=lambda _: _select_panel_mode(3),
    )
    btn_panel_3b = mo.ui.button(
        label="🔊 3b. Filtered-Out n̂(t) (Removed)",
        on_click=lambda _: _select_panel_mode(4),
    )

    mic_live_refresh = mo.ui.refresh(
        options=["1s", "2s", "5s"],
        label="Live UI Refresh",
    )

    return (
        btn_panel_1a,
        btn_panel_1b,
        btn_panel_3a,
        btn_panel_3b,
        btn_panel_mix,
        btn_sim_mic,
        btn_start_mic,
        btn_stop_mic,
        mic_beta_slider,
        mic_latency_menu,
        mic_live_refresh,
        mic_mask_menu,
        mic_noise_menu,
        mic_noise_slider,
        mic_play_menu,
        mic_thresh_slider,
    )


@app.cell
def _(mo):
    slide_1_intro = mo.md(
        """
        # Supervised Speech Separation via Time-Frequency Masking
        ### From Fourier Analysis to Ideal Binary & Ratio Masks (IBM & IRM)

        - **Goal:** Understand how single-channel speech separation works in the time-frequency domain
        - **Roadmap:** Motivation → FT → STFT → IBM & IRM → Results & Live Demo → Outlook
        - **Primary Source:** Y. Wang, A. Narayanan, & D. Wang (2014), *"On Training Targets for Supervised Speech Separation,"* IEEE/ACM TASLP, 22(12), 1849–1858
        """
    )
    slide_1_intro
    return (slide_1_intro,)


@app.cell
def _(mo):
    slide_2_motivation = mo.md(
        """
        ## Motivation: The Cocktail Party Problem

        - **Task:** Extract one target voice $s(t)$ from a single-microphone mixture containing noise $n(t)$:
          $$x(t) = s(t) + n(t)$$
        - **Why it is hard:**
          - Monaural (1 channel): 1 observation, $\\ge 2$ unknowns (underdetermined)
          - Speech and noise overlap completely in time
        - **Applications:** Hearing aids, teleconferencing, robust ASR

        ---
        *Sources: Cherry (1953), JASA 25(5); Wang, Narayanan, & Wang (2014), Sec. I–II.*
        """
    )
    slide_2_motivation
    return (slide_2_motivation,)


@app.cell
def _(
    btn_t0_play_clean,
    btn_t0_play_mix,
    btn_t0_play_noise,
    engine,
    get_ui_bump,
    mo,
    render_top_bars,
    shared_state_token,
):
    _ = (shared_state_token, get_ui_bump())
    fig_0, status_0 = engine.render_slide_0()

    _bottom_bar = mo.hstack(
        [
            mo.hstack(
                [btn_t0_play_clean, btn_t0_play_noise, btn_t0_play_mix],
                gap=0.5,
            ),
            mo.md(f"**{status_0}**"),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    slide_0_view = mo.vstack(
        [
            render_top_bars("Demo: Hearing the Problem (Setup & Mixture)", include_shared_bar=True),
            fig_0,
            _bottom_bar,
        ],
        gap=0.35,
    )
    slide_0_view
    return (slide_0_view,)


@app.cell
def _(mo):
    slide_4_ft = mo.md(
        """
        ## The Fourier Transform (FT): Seeing Frequencies

        - **Core idea:** Project $x(t)$ onto complex exponentials $e^{-j 2\\pi f t}$ (inner product):
          $$X(f) = \\int_{-\\infty}^{\\infty} x(t)\\, e^{-j 2\\pi f t}\\, dt, \\qquad X[k] = \\sum_{n=0}^{N-1} x[n]\\, e^{-j 2\\pi k n / N}$$
        - **Intuition:**
          - Matching probe frequency $\\to$ constructive integral (spectral peak)
          - Mismatched frequency $\\to$ positive & negative lobes cancel ($\\approx 0$)
        - **Takeaway:** Sources overlapping in time can be separated if they occupy different frequencies

        ---
        *Source: Oppenheim & Schafer (2010), Discrete-Time Signal Processing (3rd ed.), Ch. 2 & Ch. 8.*
        """
    )
    slide_4_ft
    return (slide_4_ft,)


@app.cell
def _(
    btn_1a_match,
    btn_1a_mismatch,
    btn_play_1a,
    cb_ft_0,
    cb_ft_1,
    cb_ft_2,
    cb_ft_3,
    cb_ft_4,
    cb_reverse_1b,
    engine,
    get_ui_bump,
    mo,
    probe_slider,
    shared_state_token,
    shift_slider_0,
    shift_slider_1,
    shift_slider_2,
    shift_slider_3,
    shift_slider_4,
):
    _ = (shared_state_token, get_ui_bump())
    engine.compute_ft_signals(
        [cb_ft_0.value, cb_ft_1.value, cb_ft_2.value, cb_ft_3.value, cb_ft_4.value],
        float(probe_slider.value),
        [
            float(shift_slider_0.value),
            float(shift_slider_1.value),
            float(shift_slider_2.value),
            float(shift_slider_3.value),
            float(shift_slider_4.value),
        ],
        bool(cb_reverse_1b.value),
    )
    fig_1a = engine.render_slide_1a()

    _controls_1a = mo.hstack(
        [
            probe_slider,
            mo.hstack([btn_1a_match, btn_1a_mismatch, btn_play_1a], gap=0.4),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    slide_1a_view = mo.vstack(
        [
            mo.md("### Demo: FT Superposition & Frequency Probing"),
            _controls_1a,
            fig_1a,
        ],
        gap=0.35,
    )
    slide_1a_view
    return (slide_1a_view,)


@app.cell
def _(
    btn_1b_align,
    btn_1b_mix,
    btn_1b_sound,
    btn_1b_spread,
    btn_play_1b,
    cb_ft_0,
    cb_ft_1,
    cb_ft_2,
    cb_ft_3,
    cb_ft_4,
    cb_reverse_1b,
    engine,
    get_ui_bump,
    inline_audio,
    mo,
    probe_slider,
    render_top_bars,
    shared_state_token,
    shift_slider_0,
    shift_slider_1,
    shift_slider_2,
    shift_slider_3,
    shift_slider_4,
):
    _ = (shared_state_token, get_ui_bump())
    engine.compute_ft_signals(
        [cb_ft_0.value, cb_ft_1.value, cb_ft_2.value, cb_ft_3.value, cb_ft_4.value],
        float(probe_slider.value),
        [
            float(shift_slider_0.value),
            float(shift_slider_1.value),
            float(shift_slider_2.value),
            float(shift_slider_3.value),
            float(shift_slider_4.value),
        ],
        bool(cb_reverse_1b.value),
    )
    fig_1b = engine.render_slide_1b()

    _row_comp_1b = mo.hstack(
        [
            mo.hstack(
                [
                    mo.md("**Components:**"),
                    cb_ft_0,
                    cb_ft_1,
                    cb_ft_2,
                    cb_ft_3,
                    cb_ft_4,
                ],
                align="center",
                gap=0.6,
            ),
            mo.hstack(
                [
                    mo.md("**Presets & Actions:**"),
                    btn_1b_align,
                    btn_1b_spread,
                    btn_1b_sound,
                    btn_1b_mix,
                    cb_reverse_1b,
                ],
                align="center",
                gap=0.4,
            ),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    _row_shifts_1b = mo.hstack(
        [
            shift_slider_0,
            shift_slider_1,
            shift_slider_2,
            shift_slider_3,
            shift_slider_4,
            btn_play_1b,
            inline_audio(
                engine.sig_row3_play
                if engine.sig_row3_play.size > 0
                else engine.sig_row3_curr,
                normalize=True,
            ),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    slide_1b_view = mo.vstack(
        [
            render_top_bars("1b. FT: Time-Shift Limitation", include_shared_bar=True),
            _row_comp_1b,
            _row_shifts_1b,
            fig_1b,
        ],
        gap=0.35,
    )
    slide_1b_view
    return (slide_1b_view,)


@app.cell
def _(mo):
    slide_6_stft = mo.md(
        """
        ## Why Global FT Fails for Speech → Short-Time FT (STFT)

        - **Limitation of global FT:** Speech is non-stationary; global $|X(f)|$ discards **when** frequencies occur:
          $$x(t - t_0) \\;\\xrightarrow{\\mathcal{F}}\\; e^{-j 2\\pi f t_0} X(f) \\implies |X_{\\text{shifted}}(f)| = |X(f)|$$
        - **STFT:** Window $x[m]$ with a sliding Hann window $w[m - nH]$:
          $$X(k, n) = \\sum_{m} x[m]\\, w[m - nH]\\, e^{-j 2\\pi k m / N} \\quad \\Longrightarrow \\quad X(k,n) = S(k,n) + N(k,n)$$
        - **Time-frequency trade-off:** Short window $\\to$ sharp time; long window $\\to$ sharp frequency ($20\\text{–}32\\text{ ms}$ for speech)

        ---
        *Sources: Oppenheim & Schafer (2010), Ch. 2 & 10.3; Allen (1977), IEEE TASSP; Wang et al. (2014), Sec. III-A.*
        """
    )
    slide_6_stft
    return (slide_6_stft,)


@app.cell
def _(
    btn_play_sig2,
    btn_win_128,
    btn_win_32,
    btn_win_8,
    btn_win_full,
    cb_stft_0,
    cb_stft_1,
    cb_stft_2,
    cb_stft_3,
    cb_stft_4,
    cb_use_shifted,
    engine,
    get_ui_bump,
    mo,
    shared_state_token,
    shift_slider_0,
    shift_slider_1,
    shift_slider_2,
    shift_slider_3,
    shift_slider_4,
    time_slider,
    win_slider,
):
    _ = (
        shared_state_token,
        get_ui_bump(),
        shift_slider_0.value,
        shift_slider_1.value,
        shift_slider_2.value,
        shift_slider_3.value,
        shift_slider_4.value,
    )
    engine.recompute_part2_stft(
        mask2=[
            cb_stft_0.value,
            cb_stft_1.value,
            cb_stft_2.value,
            cb_stft_3.value,
            cb_stft_4.value,
        ],
        use_shifted=bool(cb_use_shifted.value),
        win_ms=float(win_slider.value),
        tau_sec=float(time_slider.value),
    )
    fig_2, info_2 = engine.render_slide_2()

    _row_win_2 = mo.hstack(
        [
            win_slider,
            mo.hstack([btn_win_8, btn_win_32, btn_win_128, btn_win_full, btn_play_sig2], gap=0.4),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    _row_tau_2 = mo.hstack(
        [
            time_slider,
            mo.md(f"**{info_2}**"),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    slide_2_view = mo.vstack(
        [
            mo.md("### Demo: STFT Sliding Window & T-F Resolution"),
            _row_win_2,
            _row_tau_2,
            fig_2,
        ],
        gap=0.35,
    )
    slide_2_view
    return (slide_2_view,)


@app.cell
def _(mo):
    slide_8_masking = mo.md(
        """
        ## Time-Frequency Masking & Supervised Separation

        - **Core idea:** Multiply mixture STFT $X(k,n)$ by a mask $M(k,n)$ and resynthesize via iSTFT:
          $$\\hat{S}(k,n) = M(k,n) \\cdot X(k,n)$$
        - **Mixture phase:** Reconstruct waveform using $|\\hat{S}(k,n)|$ and noisy phase $\\angle X(k,n)$
        - **Oracle target vs. Supervised DNN:**
          - **Training:** Clean $S, N$ are known $\\to$ compute ideal mask as training target
          - **Testing:** DNN predicts $\\hat{M}(k,n)$ from mixture features alone

        ---
        *Sources: Wang & Brown (2006), CASA; Wang, Narayanan, & Wang (2014), Sec. I–II.*
        """
    )
    slide_8_masking
    return (slide_8_masking,)


@app.cell
def _(mo):
    slide_9_ibm = mo.md(
        """
        ## Ideal Binary Mask (IBM)

        - **Local SNR** in T-F bin $(k,n)$:
          $$\\mathrm{SNR}_{\\text{dB}}(k,n) = 10\\log_{10}\\!\\left(\\frac{|S(k,n)|^2}{|N(k,n)|^2}\\right)$$
        - **Definition (Eq. 2):**
          $$\\mathrm{IBM}(k,n) = \\begin{cases} 1, & \\mathrm{SNR}_{\\text{dB}}(k,n) \\ge \\mathrm{LC} \\\\ 0, & \\text{otherwise} \\end{cases}$$
        - **Trade-off:** Preserves speech T-F pattern ($\\to$ strong **intelligibility**), but hard $\\{0,1\\}$ gating causes **musical noise**

        ---
        *Sources: Wang (2005); Brungart et al. (2006), JASA 120(6); Wang et al. (2014), Sec. II-A (Eq. 2).*
        """
    )
    slide_9_ibm
    return (slide_9_ibm,)


@app.cell
def _(
    beta_slider,
    btn_3a_play_clean,
    btn_3a_play_ibm,
    btn_3a_play_mix,
    btn_snr_0,
    btn_snr_m5,
    btn_snr_p5,
    engine,
    get_ui_bump,
    mo,
    shared_state_token,
    threshold_slider,
):
    _ = (shared_state_token, get_ui_bump())
    engine.recompute_mask_signals(
        lc_db=float(threshold_slider.value),
        beta=float(beta_slider.value),
    )
    fig_3a = engine.render_slide_3a()

    _top_3a = mo.hstack(
        [
            threshold_slider,
            mo.hstack([mo.md("**Mixture SNR:**"), btn_snr_p5, btn_snr_0, btn_snr_m5], align="center", gap=0.4),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    _bottom_3a = mo.hstack(
        [
            mo.hstack([btn_3a_play_clean, btn_3a_play_mix, btn_3a_play_ibm], gap=0.5),
            mo.md(f"**{engine.status_ibm_text}**"),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    slide_3a_view = mo.vstack(
        [
            mo.md("### Demo: Ideal Binary Mask (IBM)"),
            _top_3a,
            fig_3a,
            _bottom_3a,
        ],
        gap=0.35,
    )
    slide_3a_view
    return (slide_3a_view,)


@app.cell
def _(mo):
    slide_11_irm = mo.md(
        """
        ## Ideal Ratio Mask (IRM)

        - **Definition (Eq. 3):**
          $$\\mathrm{IRM}(k,n) = \\left(\\frac{|S(k,n)|^2}{|S(k,n)|^2 + |N(k,n)|^2}\\right)^{\\beta} = \\left(\\frac{\\mathrm{SNR}(k,n)}{\\mathrm{SNR}(k,n) + 1}\\right)^{\\beta}$$
        - **Wiener connection:** $\\beta = 1$ is power-ratio Wiener; $\\beta = 0.5$ ($\\sqrt{\\text{Wiener}}$) is optimal in Wang et al. (2014)
        - **Why IRM beats IBM:** Smooth $[0,1]$ gain attenuates noise proportionally, reducing musical noise and prediction-error sensitivity

        ---
        *Sources: Srinivasan et al. (2006), Speech Comm. 48(11); Lim & Oppenheim (1979), Proc. IEEE; Wang et al. (2014), Sec. II-C (Eq. 3).*
        """
    )
    slide_11_irm
    return (slide_11_irm,)


@app.cell
def _(
    beta_slider,
    btn_3b_play_clean,
    btn_3b_play_ibm,
    btn_3b_play_irm,
    btn_3b_play_mix,
    btn_quiz_a,
    btn_quiz_b,
    btn_quiz_new,
    btn_quiz_reveal,
    engine,
    get_ui_bump,
    mo,
    shared_state_token,
    threshold_slider,
):
    _ = (shared_state_token, get_ui_bump())
    engine.recompute_mask_signals(
        lc_db=float(threshold_slider.value),
        beta=float(beta_slider.value),
    )
    fig_3b = engine.render_slide_3b()

    _top_3b = mo.hstack(
        [
            beta_slider,
            mo.md(f"**{engine.status_irm_text}**"),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    _bottom_3b = mo.hstack(
        [
            mo.hstack([btn_3b_play_clean, btn_3b_play_mix, btn_3b_play_ibm, btn_3b_play_irm], gap=0.4),
            mo.hstack(
                [
                    mo.md("**A/B Quiz:**"),
                    btn_quiz_new,
                    btn_quiz_a,
                    btn_quiz_b,
                    btn_quiz_reveal,
                    mo.md(f"*{engine.quiz_status_text}*"),
                ],
                align="center",
                gap=0.35,
            ),
        ],
        justify="space-between",
        align="center",
        wrap=True,
    )

    slide_3b_view = mo.vstack(
        [
            mo.md("### Demo: Ideal Ratio Mask (IRM) vs. IBM"),
            _top_3b,
            fig_3b,
            _bottom_3b,
        ],
        gap=0.3,
    )
    slide_3b_view
    return (slide_3b_view,)


@app.cell
def _(mo):
    slide_13_results = mo.md(
        """
        ## Empirical Findings (Wang et al., 2014)

        - **Setup:** 16 kHz TIMIT + 5 noises ($-5, 0, +5\\text{ dB}$ SNR); fixed 3-layer ReLU DNN comparing 6 training targets
        - **Metrics:** **STOI** (intelligibility), **PESQ** (perceived quality), **Target-based SNR**
        - **Key takeaways:**
          1. **Masking targets (IRM, FFT-MASK) outperform direct spectral targets (FFT-MAG, GF-POW)**
          2. **IRM achieves the best overall balance:** matches/exceeds IBM on STOI while substantially improving PESQ and generalizing to unseen noises

        ---
        *Sources: Wang et al. (2014), Sec. III–IV; Taal et al. (2011), IEEE TASLP (STOI); Rix et al. (2001), ICASSP (PESQ).*
        """
    )
    slide_13_results
    return (slide_13_results,)


@app.cell
def _(
    btn_start_mic,
    btn_stop_mic,
    engine,
    get_ui_bump,
    mic_beta_slider,
    mic_latency_menu,
    mic_live_refresh,
    mic_mask_menu,
    mic_noise_menu,
    mic_noise_slider,
    mic_play_menu,
    mic_thresh_slider,
    mo,
    shared_state_token,
    sse,
):
    _ = (shared_state_token, get_ui_bump(), mic_live_refresh.value)
    engine.set_mic_latency_preset(str(mic_latency_menu.value))
    engine.sync_live_mic_params(
        mask_text=str(mic_mask_menu.value),
        noise_name=str(mic_noise_menu.value),
        play_mode=int(mic_play_menu.value),
        noise_db=float(mic_noise_slider.value),
        thresh_db=float(mic_thresh_slider.value),
        beta=float(mic_beta_slider.value),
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

    slide_4_view = mo.vstack(
        [
            mo.md("### Demo: Live Microphone (IBM / IRM)"),
            _top_mic,
            fig_4,
        ],
        gap=0.3,
    )
    slide_4_view
    return (slide_4_view,)


@app.cell
def _(mo):
    slide_15_outlook = mo.md(
        """
        ## Limitations, Future Work & Conclusion

        - **Limitations:**
          - Ideal masks are **oracle** targets during training (clean $S, N$ required)
          - Real-valued masks keep **mixture phase** $\\angle X(k,n)$, capping quality at very low SNR
        - **Future Work:** Complex Ratio Masking (**cIRM**) to jointly enhance magnitude and phase; end-to-end / generative models
        - **Summary:**
          1. **STFT** exposes local T-F structure that global FT hides
          2. **IBM** preserves speech patterns for intelligibility, at the cost of gating artifacts
          3. **IRM** ($\\beta = 0.5$) yields smooth attenuation, higher quality, and a stronger DNN target

        ---
        *Sources: Wang et al. (2014), Sec. V; Williamson, Wang, & Wang (2016), IEEE/ACM TASLP 24(3) (cIRM).*
        """
    )
    slide_15_outlook
    return (slide_15_outlook,)


if __name__ == "__main__":
    app.run()
