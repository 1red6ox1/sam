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
    import base64
    import io
    from pathlib import Path
    import sys
    import wave

    import marimo as mo
    import numpy as np

    _here = Path(__file__).resolve().parent
    if str(_here) not in sys.path:
        sys.path.insert(0, str(_here))

    import speech_separation_engine as sse

    engine = sse.SpeechSeparationEngine(enable_audio=False)
    TOTAL_SLIDES = 18

    _seq = {"n": 0}

    def next_seq() -> int:
        _seq["n"] += 1
        return _seq["n"]

    def toggle_mask(mask: list[bool], idx: int) -> list[bool]:
        out = list(mask)
        out[idx] = not out[idx]
        if not any(out):
            out[idx] = True
        return out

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
        ),
        allow_self_loops=True,
    )
    get_stft_preset, set_stft_preset = mo.state(
        (
            [False, False, False, True, False],
            20.0,
            0.55,
            0,
        ),
        allow_self_loops=True,
    )
    get_ui_bump, set_ui_bump = mo.state(0)

    def bump_ui() -> None:
        set_ui_bump(next_seq())

    def wav_data_uri(sig: np.ndarray, fs: int) -> str:
        arr = np.asarray(sig, dtype=np.float64).ravel()
        if arr.size == 0:
            arr = np.zeros(160, dtype=np.float64)
        arr = np.clip(arr, -1.0, 1.0)
        pcm = (arr * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(fs))
            wf.writeframes(pcm.tobytes())
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:audio/wav;base64,{b64}"

    def clickable_2x2_grid(panels, fs: int, height_px: int = 565):
        tiles_html = []
        for idx, (tag, png_bytes, audio_sig) in enumerate(panels):
            img_b64 = base64.b64encode(png_bytes).decode("ascii")
            if audio_sig is not None:
                audio_uri = wav_data_uri(audio_sig, fs)
                aid = f"aud_{tag}_{idx}"
                tiles_html.append(
                    f"""
                    <div class="tile playable" data-aid="{aid}" onclick="togglePlay(this, '{aid}')">
                        <span class="badge">▶ Click to play</span>
                        <img src="data:image/png;base64,{img_b64}" alt="{tag}" />
                        <audio id="{aid}" preload="auto" src="{audio_uri}"></audio>
                    </div>
                    """
                )
            else:
                tiles_html.append(
                    f"""
                    <div class="tile static">
                        <img src="data:image/png;base64,{img_b64}" alt="{tag}" />
                    </div>
                    """
                )

        doc = f"""<!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      html, body {{ width: 100%; height: 100%; overflow: hidden; background: transparent; font-family: system-ui, -apple-system, sans-serif; }}
      .grid {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        grid-template-rows: 1fr 1fr;
        gap: 6px;
        width: 100%;
        height: 100%;
        padding: 2px;
      }}
      .tile {{
        position: relative;
        border: 2px solid #d8dee9;
        border-radius: 6px;
        overflow: hidden;
        background: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
      }}
      .tile.playable {{ cursor: pointer; }}
      .tile.playable:hover {{
        border-color: #5e81ac;
        box-shadow: 0 1px 6px rgba(94, 129, 172, 0.25);
      }}
      .tile.playing {{
        border-color: #e67e00 !important;
        box-shadow: 0 0 0 2px rgba(230, 126, 0, 0.28) !important;
      }}
      .tile img {{
        width: 100%;
        height: 100%;
        object-fit: contain;
        display: block;
        user-select: none;
        pointer-events: none;
      }}
      .badge {{
        position: absolute;
        bottom: 5px;
        right: 6px;
        font-size: 10px;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 4px;
        background: rgba(46, 52, 64, 0.72);
        color: #ffffff;
        opacity: 0.78;
        pointer-events: none;
        transition: opacity 0.15s ease, background 0.15s ease;
      }}
      .tile.playable:hover .badge {{ opacity: 1.0; }}
      .tile.playing .badge {{
        background: #e67e00;
        opacity: 1.0;
      }}
    </style>
    </head>
    <body>
      <div class="grid">
        {''.join(tiles_html)}
      </div>
      <script>
        let currentAudio = null;
        let currentTile = null;
        function resetTile(tile) {{
          if (!tile) return;
          tile.classList.remove('playing');
          const b = tile.querySelector('.badge');
          if (b) b.textContent = '▶ Click to play';
        }}
        function togglePlay(tile, aid) {{
          const aud = document.getElementById(aid);
          if (!aud) return;
          if (currentAudio && currentAudio !== aud) {{
            currentAudio.pause();
            currentAudio.currentTime = 0;
            resetTile(currentTile);
          }}
          if (!aud.paused) {{
            aud.pause();
            aud.currentTime = 0;
            resetTile(tile);
            currentAudio = null;
            currentTile = null;
            return;
          }}
          aud.currentTime = 0;
          tile.classList.add('playing');
          const b = tile.querySelector('.badge');
          if (b) b.textContent = '■ Playing';
          currentAudio = aud;
          currentTile = tile;
          aud.onended = () => {{
            resetTile(tile);
            if (currentAudio === aud) {{ currentAudio = null; currentTile = null; }}
          }};
          aud.play().catch(() => resetTile(tile));
        }}
      </script>
    </body>
    </html>"""
        return mo.iframe(doc, width="100%", height=f"{height_px}px")

    def play_button_widget(
        sig: np.ndarray, fs: int, label: str = "▶ Play Signal", height_px: int = 36
    ):
        arr = np.asarray(sig, dtype=np.float64).ravel()
        peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        scaled = (0.85 * arr / peak) if peak > 1e-9 else arr
        audio_uri = wav_data_uri(scaled, fs)
        doc = f"""<!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      html, body {{ width: 100%; height: 100%; overflow: hidden; background: transparent; font-family: system-ui, -apple-system, sans-serif; }}
      button {{
        width: 100%;
        height: 100%;
        border: 1px solid #cbd5e1;
        border-radius: 6px;
        background: #f8fafc;
        color: #1e293b;
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease;
      }}
      button:hover {{
        border-color: #5e81ac;
        background: #eff6ff;
      }}
      button.playing {{
        border-color: #e67e00;
        background: #fff7ed;
        color: #c2410c;
      }}
    </style>
    </head>
    <body>
      <button id="playBtn" type="button" onclick="togglePlay()">{label}</button>
      <audio id="aud" preload="auto" src="{audio_uri}"></audio>
      <script>
        const btn = document.getElementById('playBtn');
        const aud = document.getElementById('aud');
        const idleLabel = {label!r};
        function resetBtn() {{
          btn.classList.remove('playing');
          btn.textContent = idleLabel;
        }}
        function togglePlay() {{
          if (!aud.paused) {{
            aud.pause();
            aud.currentTime = 0;
            resetBtn();
            return;
          }}
          aud.currentTime = 0;
          btn.classList.add('playing');
          btn.textContent = '■ Playing';
          aud.onended = resetBtn;
          aud.play().catch(resetBtn);
        }}
      </script>
    </body>
    </html>"""
        return mo.iframe(doc, width="100%", height=f"{height_px}px")

    def fig_to_img(fig, max_height_px: int = 565):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return mo.Html(
            f'<img src="data:image/png;base64,{b64}" '
            f'style="width:100%;max-height:{max_height_px}px;object-fit:contain;display:block;" />'
        )

    _SLIDE_CSS = """
    <style>
      .reveal [data-testid="slide-scroll-container"] > div {
        height: 100% !important;
        min-height: 100% !important;
        align-items: stretch !important;
      }
      .reveal .mo-slide-content {
        width: calc(100% - 40px) !important;
        height: 100% !important;
        min-height: 0 !important;
        margin: 0 20px !important;
        padding: 16px 0 22px 0 !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: flex-start !important;
        box-sizing: border-box !important;
      }
      .reveal .mo-slide-content > :only-child,
      .reveal .mo-slide-content .output,
      .reveal .mo-slide-content .output > :only-child {
        width: 100% !important;
        height: 100% !important;
        flex: 1 1 0% !important;
        min-height: 0 !important;
        margin: 0 !important;
        display: flex !important;
        flex-direction: column !important;
      }
      .mo-slides-theme .mo-slide-content h2 {
        margin: 0.3rem 0 0.85rem 0 !important;
        font-size: 2.25rem !important;
        line-height: 1.22 !important;
      }
      .mo-slides-theme .mo-slide-content h3 {
        margin: 0.05rem 0 0.25rem 0 !important;
        font-size: 1.32rem !important;
        line-height: 1.2 !important;
      }
      .mo-slides-theme .mo-slide-content p,
      .mo-slides-theme .mo-slide-content li {
        margin-top: 0.38rem !important;
        margin-bottom: 0.38rem !important;
        font-size: 1.42rem !important;
        line-height: 1.46 !important;
      }
      .mo-slides-theme .mo-slide-content ul,
      .mo-slides-theme .mo-slide-content ol {
        margin-top: 0.2rem !important;
        margin-bottom: 0.4rem !important;
      }
      .mo-slides-theme .mo-slide-content .katex-display {
        margin: 0.72rem 0 !important;
        font-size: 1.24em !important;
      }
      .mo-slides-theme .mo-slide-content table {
        margin: 0.45rem 0 !important;
        font-size: 0.96rem !important;
      }
      .mo-slides-theme .mo-slide-content th,
      .mo-slides-theme .mo-slide-content td {
        padding: 0.34rem 0.6rem !important;
      }
      .mo-slides-theme .sam-compact-slide h2 {
        font-size: 1.95rem !important;
        margin: 0.2rem 0 0.6rem 0 !important;
      }
      .mo-slides-theme .sam-compact-slide p,
      .mo-slides-theme .sam-compact-slide li {
        font-size: 1.18rem !important;
        line-height: 1.42 !important;
        margin-top: 0.28rem !important;
        margin-bottom: 0.28rem !important;
      }
    </style>
    """

    def slide_frame(
        section: str, slide_num: int, content, refs: str = "", compact: bool = False
    ):
        header = mo.Html(
            f"""{_SLIDE_CSS}
            <div style="display:flex;justify-content:space-between;align-items:center;
                        border-bottom:1px solid #d8dee9;padding:0 0 5px 0;margin-bottom:4px;
                        font-size:0.86rem;color:#4c566a;letter-spacing:0.04em;flex-shrink:0;">
                <span style="font-weight:600;text-transform:uppercase;">{section}</span>
                <span style="font-weight:600;font-variant-numeric:tabular-nums;">{slide_num} / {TOTAL_SLIDES}</span>
            </div>
            """
        )
        body_el = (
            mo.vstack([content]).style({"flex": "1 1 0%", "min-height": "0"})
            if not compact
            else mo.Html(f'<div class="sam-compact-slide">{content.text}</div>')
        )
        top_group = mo.vstack([header, body_el], gap=0.18).style(
            {
                "flex": "1 1 0%",
                "min-height": "0",
                "display": "flex",
                "flex-direction": "column",
                "overflow": "hidden",
            }
        )
        footer_html = (
            f"""
            <div style="border-top:1px solid #d8dee9;padding:7px 68px 2px 0;flex-shrink:0;
                        font-size:0.86rem;line-height:1.36;color:#5c6773;">
                {refs}
            </div>
            """
            if refs
            else """
            <div style="border-top:1px solid #d8dee9;padding:6px 0 4px 0;min-height:16px;flex-shrink:0;"></div>
            """
        )
        return mo.vstack(
            [top_group, mo.Html(footer_html)],
            justify="space-between",
            gap=0.15,
        ).style(
            {
                "height": "100%",
                "width": "100%",
                "flex": "1 1 0%",
                "min-height": "0",
                "display": "flex",
                "flex-direction": "column",
                "overflow": "hidden",
                "box-sizing": "border-box",
            }
        )

    return (
        clickable_2x2_grid,
        engine,
        fig_to_img,
        get_ft_state,
        get_shared_preset,
        get_stft_preset,
        get_ui_bump,
        mo,
        next_seq,
        play_button_widget,
        set_ft_state,
        set_shared_preset,
        set_stft_preset,
        slide_frame,
        toggle_mask,
    )


@app.cell
def _(engine, mo, next_seq, set_shared_preset):
    def _apply_paper_0db(_: object) -> None:
        t_name = "Spoken target: separation"
        n_name = "Babble (NOISEX-92)"
        engine.set_shared_selection(target_name=t_name, noise_name=n_name)
        g_db = engine.compute_snr_preset_gain_db(0.0)
        set_shared_preset((t_name, n_name, round(g_db, 1), next_seq()))

    def _apply_ibm_fails(_: object) -> None:
        t_name = "Spoken target: speech"
        n_name = "SSN (speech-shaped noise)"
        set_shared_preset((t_name, n_name, 18.0, next_seq()))

    btn_preset_0db = mo.ui.button(
        label="0 dB (Paper)",
        on_click=_apply_paper_0db,
        full_width=True,
    )
    btn_preset_ibm_fails = mo.ui.button(
        label="IBM Fails",
        kind="warn",
        on_click=_apply_ibm_fails,
        full_width=True,
    )
    return btn_preset_0db, btn_preset_ibm_fails


@app.cell
def _(engine, get_shared_preset, mo):
    _preset_t, _preset_n, _preset_gain, _ = get_shared_preset()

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
        full_width=True,
    )
    shared_noise_menu = mo.ui.dropdown(
        options=list(engine.noise_names),
        value=_n_val,
        label="Noise",
        full_width=True,
    )
    shared_gain_slider = mo.ui.slider(
        start=-18.0,
        stop=18.0,
        step=0.1,
        value=round(float(_preset_gain), 1),
        label="Noise Gain (dB)",
        show_value=True,
        full_width=True,
    )
    return shared_gain_slider, shared_noise_menu, shared_target_menu


@app.cell
def _(engine, shared_gain_slider, shared_noise_menu, shared_target_menu):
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
    )
    return (shared_state_token,)


@app.cell
def _(mo, next_seq, set_ft_state):
    btn_ft_match_150 = mo.ui.button(
        label="Match",
        on_click=lambda _: set_ft_state(lambda prev: (prev[0], 150.0, next_seq())),
    )
    btn_ft_match_450 = mo.ui.button(
        label="Match",
        on_click=lambda _: set_ft_state(lambda prev: (prev[0], 450.0, next_seq())),
    )
    btn_ft_match_850 = mo.ui.button(
        label="Match",
        on_click=lambda _: set_ft_state(lambda prev: (prev[0], 850.0, next_seq())),
    )
    return (
        btn_ft_match_150,
        btn_ft_match_450,
        btn_ft_match_850,
    )


@app.cell
def _(get_ft_state, mo, next_seq, set_ft_state, toggle_mask):
    ft_active_mask, _ft_probe, _ = get_ft_state()
    probe_slider = mo.ui.slider(
        start=50,
        stop=1200,
        step=1,
        value=int(round(float(_ft_probe))),
        label="Probe Frequency (Hz)",
        show_value=True,
        full_width=True,
    )
    btn_ft_tog_150 = mo.ui.button(
        label="150 Hz",
        kind="success" if ft_active_mask[0] else "neutral",
        on_click=lambda _: set_ft_state(
            lambda prev: (toggle_mask(prev[0], 0), prev[1], next_seq())
        ),
    )
    btn_ft_tog_450 = mo.ui.button(
        label="450 Hz",
        kind="success" if ft_active_mask[1] else "neutral",
        on_click=lambda _: set_ft_state(
            lambda prev: (toggle_mask(prev[0], 1), prev[1], next_seq())
        ),
    )
    btn_ft_tog_850 = mo.ui.button(
        label="850 Hz",
        kind="success" if ft_active_mask[2] else "neutral",
        on_click=lambda _: set_ft_state(
            lambda prev: (toggle_mask(prev[0], 2), prev[1], next_seq())
        ),
    )
    btn_ft_tog_speech = mo.ui.button(
        label="Speech",
        kind="success" if ft_active_mask[3] else "neutral",
        on_click=lambda _: set_ft_state(
            lambda prev: (toggle_mask(prev[0], 3), prev[1], next_seq())
        ),
        full_width=True,
    )
    return (
        btn_ft_tog_150,
        btn_ft_tog_450,
        btn_ft_tog_850,
        btn_ft_tog_speech,
        ft_active_mask,
        probe_slider,
    )


@app.cell
def _(engine, mo, next_seq, set_stft_preset):
    btn_stft_preset_period = mo.ui.button(
        label="1 Period (150 Hz)",
        on_click=lambda _: set_stft_preset(
            ([True, False, False, False, False], round(1000.0 / 150.0, 1), 0.50, next_seq())
        ),
        full_width=True,
    )
    btn_stft_preset_paper = mo.ui.button(
        label="Paper (20 ms)",
        on_click=lambda _: set_stft_preset(
            lambda prev: (prev[0], 20.0, 0.50, next_seq())
        ),
        full_width=True,
    )

    def _apply_full_clip(_: object) -> None:
        def _upd(prev):
            max_ms = float(engine.get_stft_max_win_ms(prev[0], False))
            return (prev[0], max_ms, round(0.5 * max_ms / 1000.0, 2), next_seq())

        set_stft_preset(_upd)

    btn_stft_preset_full = mo.ui.button(
        label="Full Clip",
        on_click=_apply_full_clip,
        full_width=True,
    )
    return (
        btn_stft_preset_full,
        btn_stft_preset_paper,
        btn_stft_preset_period,
    )


@app.cell
def _(
    engine,
    get_stft_preset,
    mo,
    next_seq,
    set_stft_preset,
    shared_state_token,
    toggle_mask,
):
    _ = shared_state_token
    stft_active_mask, _win_ms, _tau_sec, _ = get_stft_preset()

    _max_ms = float(engine.get_stft_max_win_ms(stft_active_mask, False))
    _max_tau = max(0.2, round(_max_ms / 1000.0, 2))

    win_slider = mo.ui.slider(
        start=2.0,
        stop=_max_ms,
        step=0.5,
        value=min(max(2.0, round(float(_win_ms) * 2.0) / 2.0), _max_ms),
        label="Window (ms)",
        show_value=True,
        full_width=True,
    )
    tau_slider = mo.ui.slider(
        start=0.0,
        stop=_max_tau,
        step=0.01,
        value=min(max(0.0, round(float(_tau_sec), 2)), _max_tau),
        label="Center τ (s)",
        show_value=True,
        full_width=True,
    )

    btn_stft_tog_150 = mo.ui.button(
        label="150 Hz",
        kind="success" if stft_active_mask[0] else "neutral",
        on_click=lambda _: set_stft_preset(
            lambda prev: (toggle_mask(prev[0], 0), prev[1], prev[2], next_seq())
        ),
        full_width=True,
    )
    btn_stft_tog_450 = mo.ui.button(
        label="450 Hz",
        kind="success" if stft_active_mask[1] else "neutral",
        on_click=lambda _: set_stft_preset(
            lambda prev: (toggle_mask(prev[0], 1), prev[1], prev[2], next_seq())
        ),
        full_width=True,
    )
    btn_stft_tog_850 = mo.ui.button(
        label="850 Hz",
        kind="success" if stft_active_mask[2] else "neutral",
        on_click=lambda _: set_stft_preset(
            lambda prev: (toggle_mask(prev[0], 2), prev[1], prev[2], next_seq())
        ),
        full_width=True,
    )
    btn_stft_tog_speech = mo.ui.button(
        label="Speech",
        kind="success" if stft_active_mask[3] else "neutral",
        on_click=lambda _: set_stft_preset(
            lambda prev: (toggle_mask(prev[0], 3), prev[1], prev[2], next_seq())
        ),
        full_width=True,
    )

    threshold_slider = mo.ui.slider(
        start=-12.0,
        stop=12.0,
        step=0.5,
        value=float(engine.ibm_lc_db),
        label="Threshold LC (dB)",
        show_value=True,
        full_width=True,
    )
    beta_slider = mo.ui.slider(
        start=0.10,
        stop=1.50,
        step=0.05,
        value=float(engine.irm_beta),
        label="Exponent β",
        show_value=True,
        full_width=True,
    )
    return (
        beta_slider,
        btn_stft_tog_150,
        btn_stft_tog_450,
        btn_stft_tog_850,
        btn_stft_tog_speech,
        stft_active_mask,
        tau_slider,
        threshold_slider,
        win_slider,
    )


@app.cell
def _(mo, slide_frame):
    slide_1_title = slide_frame(
        "Introduction",
        1,
        mo.Html(
            """
            <div style="display:flex;flex-direction:column;justify-content:center;align-items:flex-start;
                        padding:150px 8px 0 8px;">
                <h1 style="font-size:3.05rem;line-height:1.18;margin-bottom:0.9rem;">
                    Supervised Speech Separation via Time-Frequency Masking
                </h1>
                <h3 style="font-weight:400;color:#4c566a;font-size:1.58rem;margin:0;">
                    From Fourier Analysis to Ideal Binary &amp; Ratio Masks (IBM &amp; IRM)
                </h3>
            </div>
            """
        ),
        refs="Based on Y. Wang, A. Narayanan, &amp; D. Wang (2014), <em>On Training Targets for Supervised Speech Separation</em>, IEEE/ACM TASLP 22(12), 1849–1858.",
    )
    slide_1_title


@app.cell
def _(mo, slide_frame):
    slide_2_roadmap = slide_frame(
        "Overview",
        2,
        mo.md(
            """
            ## Content

            **PART I:** Problem & Toolset
            1. **Motivation & Scope** - The cocktail party problem and the oracle setting
            2. **Fourier Analysis** - Decomposing a signal into frequency components (FT)
            3. **Time-Frequency Representation** - Recovering *when* frequencies occur (STFT)

            **PART II:** Speech Separation
            1. **Time-Frequency Masking** - General separation technique, IBM (binary) & IRM (ratio)
            2. **Results** - Demo evaluation and Wang et al. (2014) findings<sup>1</sup>
            3. **Outlook & Conclusion** - Limitations, complex masking, and summary
            """
        ),
        refs="<sup>1</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), <em>On Training Targets for Supervised Speech Separation</em>, IEEE/ACM TASLP 22(12), 1849–1858.",
    )
    slide_2_roadmap


@app.cell
def _(mo, slide_frame):
    slide_3_motivation = slide_frame(
        "Motivation & Scope",
        3,
        mo.md(
            """
            ## Motivation: The Cocktail Party Problem

            - Humans effortlessly focus on one speaker in a noisy room - machines struggle with this **cocktail party problem**<sup>1</sup>
            - **Monaural additive mixture model** (single microphone)<sup>2</sup>:
              $$x(t) = s(t) + n(t)$$
              where $s(t)$ is target speech and $n(t)$ is interfering noise
            - **Why it is hard:** 1 observed signal, $\\ge 2$ unknown sources (underdetermined), overlapping continuously in time
            - **Applications:** Hearing aids, teleconferencing, robust speech recognition (ASR)<sup>2</sup>
            """
        ),
        refs=(
            "<sup>1</sup> E. C. Cherry (1953), <em>Some experiments on the recognition of speech, with one and with two ears</em>, JASA 25(5), 975–979.<br/>"
            "<sup>2</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. I–II."
        ),
    )
    slide_3_motivation


@app.cell
def _(mo, slide_frame):
    slide_4_scope = slide_frame(
        "Motivation & Scope",
        4,
        mo.md(
            """
            ## Scope: Oracle instead of NN

            - **In scope:** Signal-processing foundations (**FT → STFT → T-F Masking**) and the ideal training targets (**IBM** & **IRM**) studied by Wang et al. (2014)<sup>1</sup>
            - **Out of scope:** Neural network (NN) architecture, acoustic feature engineering, and supervised training optimization<sup>1</sup>
            - **Implication for our demonstrations - Oracle Setting:**
              - Our examples assume clean speech $s(t)$ and noise $n(t)$ are **known a priori**
              - Computing a mask with known $s(t)$ and $n(t)$ is not a standalone separator - it defines the **ideal training target** and **theoretical performance upper bound**
              - In a deployed system, a trained NN predicts this mask from the noisy mixture $x(t)$ alone<sup>1</sup>
            """
        ),
        refs="<sup>1</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. I–III.",
    )
    slide_4_scope


@app.cell
def _(mo, slide_frame):
    slide_5_ft = slide_frame(
        "Fourier Analysis",
        5,
        mo.md(
            """
            ## The Fourier Transformation (FT): Seeing Frequencies

            - **Core idea:** Project $x(t)$ onto complex exponentials to measure how much energy is present at each frequency $f$<sup>1</sup>:
              $$X(f) = \\int_{-\\infty}^{\\infty} x(t)\\, e^{-j 2\\pi f t}\\, dt$$
            - **Decomposition into $\\cos$ and $\\sin$ (Euler's formula)**<sup>1</sup>:
              $$e^{-j 2\\pi f t} = \\cos(2\\pi f t) - j\\sin(2\\pi f t)$$
              The FT can be viewed as **decomposing $x(t)$ into orthogonal $\\cos(2\\pi f t)$ and $\\sin(2\\pi f t)$ waves** across all frequencies $f$
            - **Intuition:** Matching frequency $\\to$ constructive integral (spectral peak); mismatch $\\to$ positive and negative lobes cancel ($\\approx 0$)
            """
        ),
        refs="<sup>1</sup> A. V. Oppenheim &amp; R. W. Schafer (2010), <em>Discrete-Time Signal Processing</em> (3rd ed.), Prentice Hall, Ch. 2.",
    )
    slide_5_ft


@app.cell
def _(
    btn_ft_match_150,
    btn_ft_match_450,
    btn_ft_match_850,
    btn_ft_tog_150,
    btn_ft_tog_450,
    btn_ft_tog_850,
    btn_ft_tog_speech,
    engine,
    fig_to_img,
    ft_active_mask,
    get_ui_bump,
    mo,
    play_button_widget,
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
    fig_1a = fig_to_img(engine.render_slide_1a(figsize=(9.2, 4.35)), max_height_px=505)
    _play_1a = play_button_widget(
        engine.sig_row1_curr[: engine.active_len_row1],
        engine.fs,
        label="▶ Play",
        height_px=34,
    )

    _left_1a = mo.vstack([fig_1a, probe_slider], gap=0.15).style(
        {"flex": "1 1 0%", "min-height": "0", "height": "100%", "display": "flex", "flex-direction": "column"}
    )

    _sidebar_1a = mo.vstack(
        [
            _play_1a,
            mo.md("**Signals & Match**"),
            mo.hstack(
                [btn_ft_tog_150, btn_ft_match_150],
                align="center",
                justify="space-between",
                gap=0.25,
            ),
            mo.hstack(
                [btn_ft_tog_450, btn_ft_match_450],
                align="center",
                justify="space-between",
                gap=0.25,
            ),
            mo.hstack(
                [btn_ft_tog_850, btn_ft_match_850],
                align="center",
                justify="space-between",
                gap=0.25,
            ),
            btn_ft_tog_speech,
        ],
        gap=0.28,
    ).style({"font-size": "0.84rem"})

    slide_6_ft_demo = slide_frame(
        "Fourier Analysis",
        6,
        mo.vstack(
            [
                mo.md("### Demo: FT Superposition & Frequency Probing"),
                mo.hstack([_left_1a, _sidebar_1a], widths=[4.8, 1], align="stretch", gap=0.45).style(
                    {"flex": "1 1 0%", "min-height": "0", "overflow": "hidden"}
                ),
            ],
            gap=0.1,
        ).style({"flex": "1 1 0%", "min-height": "0", "height": "100%", "display": "flex", "flex-direction": "column"}),
    )
    slide_6_ft_demo


@app.cell
def _(mo, slide_frame):
    slide_7_ft_limits = slide_frame(
        "Time-Frequency Representation",
        7,
        mo.md(
            """
            ## What Global FT Misses: Time Localization

            - Speech is **non-stationary**: pitch, formants, and consonants evolve over tens of milliseconds
            - The global FT integrates over the **entire** duration, averaging away time localization<sup>1</sup>
            - **Time-shift invariance of FT magnitude**<sup>1</sup>:
              $$x(t - t_0) \\;\\xrightarrow{\\mathcal{F}}\\; e^{-j 2\\pi f t_0} X(f) \\quad \\Longrightarrow \\quad |X_{\\text{shifted}}(f)| = |X(f)|$$
            - **Consequence:** Global $|X(f)|$ reveals *which* frequencies occurred, but not **when** - preventing separation of time-varying speech and noise
            """
        ),
        refs="<sup>1</sup> A. V. Oppenheim &amp; R. W. Schafer (2010), <em>Discrete-Time Signal Processing</em> (3rd ed.), Ch. 2 &amp; Ch. 10.",
    )
    slide_7_ft_limits


@app.cell
def _(mo, slide_frame):
    slide_8_stft = slide_frame(
        "Time-Frequency Representation",
        8,
        mo.md(
            """
            ## Short-Time Fourier Transformation (STFT)

            - **Windowing:** Introduce a localized window function $w(t)$ (non-zero only on a short interval of width $L$, zero outside); shifting it to center $\\tau$ isolates $x(t)\\,w(t - \\tau)$<sup>1,2</sup>
            - **Local FT at time $\\tau$:** Applying the Fourier Transformation to each windowed slice yields the STFT<sup>1,2</sup>:
              $$X(\\tau, f) = \\int_{-\\infty}^{\\infty} x(t)\\, w(t - \\tau)\\, e^{-j 2\\pi f t}\\, dt$$
            - **Discrete time-frequency (T-F) grid:** Evaluated on discrete frequency bins $k$ and time frames $n$, our mixture $x(t) = s(t) + n(t)$ carries directly into each T-F bin<sup>3</sup>:
              $$X(k, n) = S(k, n) + N(k, n)$$
            """
        ),
        refs=(
            "<sup>1</sup> A. V. Oppenheim &amp; R. W. Schafer (2010), Ch. 10.3. &nbsp;"
            "<sup>2</sup> J. B. Allen (1977), <em>Short term spectral analysis, synthesis, and modification by DFT</em>, IEEE TASSP 25(3), 235–238.<br/>"
            "<sup>3</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. III-A."
        ),
    )
    slide_8_stft


@app.cell
def _(mo, slide_frame):
    slide_9_stft_tradeoff = slide_frame(
        "Time-Frequency Representation",
        9,
        mo.md(
            """
            ## STFT: Time-Frequency Resolution Trade-Off

            - **Window length $L$** trades time precision against frequency precision<sup>1</sup>:
              - **Short $L$** $\\to$ sharp time localization, blurry frequency ($\\Delta f \\propto 1/L$)
              - **Long $L$** $\\to$ sharp frequency resolution, blurry time (approaching global FT)
            - **Choice of window - Hann window** (smoothly tapers edges to zero, suppressing spectral leakage)<sup>1,2</sup>:
              $$w(t) = \\begin{cases} \\tfrac{1}{2}\\left(1 + \\cos\\!\\left(\\frac{2\\pi t}{L}\\right)\\right), & |t| \\le \\frac{L}{2} \\\\ 0, & \\text{otherwise} \\end{cases}$$
            - **Speech sweet spot:** **$L = 20\\text{ ms}$** with $10\\text{ ms}$ frame shift (Wang et al., 2014)<sup>3</sup>
            """
        ),
        refs=(
            "<sup>1</sup> A. V. Oppenheim &amp; R. W. Schafer (2010), Ch. 10.3. &nbsp;"
            "<sup>2</sup> J. B. Allen (1977), IEEE TASSP 25(3), 235–238.<br/>"
            "<sup>3</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. III-A."
        ),
    )
    slide_9_stft_tradeoff


@app.cell
def _(
    btn_stft_preset_full,
    btn_stft_preset_paper,
    btn_stft_preset_period,
    btn_stft_tog_150,
    btn_stft_tog_450,
    btn_stft_tog_850,
    btn_stft_tog_speech,
    engine,
    fig_to_img,
    get_ui_bump,
    mo,
    play_button_widget,
    shared_state_token,
    slide_frame,
    stft_active_mask,
    tau_slider,
    win_slider,
):
    _ = (shared_state_token, get_ui_bump())
    engine.recompute_part2_stft(
        mask2=stft_active_mask,
        use_shifted=False,
        win_ms=float(win_slider.value),
        tau_sec=float(tau_slider.value),
    )
    _fig_2_raw, _ = engine.render_slide_2(figsize=(9.2, 4.35))
    fig_2 = fig_to_img(_fig_2_raw, max_height_px=505)
    _play_sig2 = play_button_widget(
        engine.sig_part2_curr,
        engine.fs,
        label="▶ Play",
        height_px=34,
    )

    _sliders_2 = mo.hstack([win_slider, tau_slider], widths="equal", gap=0.8)
    _left_2 = mo.vstack([fig_2, _sliders_2], gap=0.15).style(
        {"flex": "1 1 0%", "min-height": "0", "height": "100%", "display": "flex", "flex-direction": "column"}
    )

    _sidebar_2 = mo.vstack(
        [
            _play_sig2,
            mo.md("**Presets**"),
            btn_stft_preset_period,
            btn_stft_preset_paper,
            btn_stft_preset_full,
            mo.md("**Signals**"),
            btn_stft_tog_150,
            btn_stft_tog_450,
            btn_stft_tog_850,
            btn_stft_tog_speech,
        ],
        gap=0.22,
    ).style({"font-size": "0.84rem"})

    slide_10_stft_demo = slide_frame(
        "Time-Frequency Representation",
        10,
        mo.vstack(
            [
                mo.md("### Demo: STFT Sliding Window & T-F Resolution"),
                mo.hstack([_left_2, _sidebar_2], widths=[4.6, 1], align="stretch", gap=0.45).style(
                    {"flex": "1 1 0%", "min-height": "0", "overflow": "hidden"}
                ),
            ],
            gap=0.1,
        ).style({"flex": "1 1 0%", "min-height": "0", "height": "100%", "display": "flex", "flex-direction": "column"}),
    )
    slide_10_stft_demo


@app.cell
def _(mo, slide_frame):
    slide_11_masking = slide_frame(
        "Time-Frequency Masking",
        11,
        mo.md(
            """
            ## Time-Frequency Masking & Supervised Separation

            - **Masking concept (CASA)**<sup>1</sup>: Weight each noisy T-F bin $X(k,n) = |X(k,n)| e^{j\\angle X(k,n)}$ by a real-valued mask $M(k,n) \\ge 0$<sup>2</sup>:
              $$\\hat{S}(k, n) = M(k, n) \\cdot |X(k, n)|\\, e^{j\\angle X(k, n)}, \\qquad \\hat{s}(t) = \\mathrm{iSTFT}\\!\\left(\\hat{S}(k, n)\\right)$$
              The mask scales **magnitude** only while retaining the **mixture phase** $\\angle X(k,n)$, followed by overlap-add inverse STFT<sup>2</sup>
            - **Bridge to practical separation (Supervised Learning)**<sup>2</sup>:
              - During **training**, clean $S$ and $N$ define the ideal target mask $M(k,n)$
              - A **neural network** learns to predict $\\hat{M}(k,n)$ from mixture features alone for real-world separation
            """
        ),
        refs=(
            "<sup>1</sup> D. Wang &amp; G. J. Brown, Eds. (2006), <em>Computational Auditory Scene Analysis</em>, Wiley-IEEE Press.<br/>"
            "<sup>2</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. I–II."
        ),
    )
    slide_11_masking


@app.cell
def _(mo, slide_frame):
    slide_12_ibm = slide_frame(
        "Time-Frequency Masking",
        12,
        mo.md(
            """
            ## Ideal Binary Mask (IBM)

            - **Hard decision per T-F bin** using local $\\mathrm{SNR}_{\\text{dB}}(k, n) = 10\\log_{10}\\!\\left(|S(k,n)|^2 / |N(k,n)|^2\\right)$<sup>1,3</sup>:
              $$\\mathrm{IBM}(k, n) = \\begin{cases} 1, & \\mathrm{SNR}_{\\text{dB}}(k, n) \\ge \\mathrm{LC} \\\\ 0, & \\text{otherwise} \\end{cases} \\qquad (\\text{typically } \\mathrm{LC} = 0\\text{ dB})$$
            - **Strength:** Preserves speech-dominated T-F patterns $\\to$ large **intelligibility** gains<sup>2</sup>
            - **Trade-off:** Hard $\\{0,1\\}$ gating ignores degree of dominance and causes **musical noise** or speech dropout at very low SNR<sup>3</sup>
            """
        ),
        refs=(
            "<sup>1</sup> D. Wang (2005), <em>Speech Separation by Humans and Machines</em>, pp. 181–197. &nbsp;"
            "<sup>2</sup> D. S. Brungart et al. (2006), JASA 120(6), 4007–4018.<br/>"
            "<sup>3</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. II-A (Eq. 2)."
        ),
    )
    slide_12_ibm


@app.cell
def _(
    beta_slider,
    btn_preset_0db,
    btn_preset_ibm_fails,
    clickable_2x2_grid,
    engine,
    get_ui_bump,
    mo,
    shared_gain_slider,
    shared_noise_menu,
    shared_state_token,
    shared_target_menu,
    slide_frame,
    threshold_slider,
):
    _ = (shared_state_token, get_ui_bump())
    engine.recompute_mask_signals(
        lc_db=float(threshold_slider.value),
        beta=float(beta_slider.value),
    )
    _panels_ibm = engine.render_mask_panels(mode="ibm")
    _grid_ibm = clickable_2x2_grid(_panels_ibm, engine.fs)

    _sidebar_ibm = mo.vstack(
        [
            shared_target_menu,
            shared_noise_menu,
            shared_gain_slider,
            threshold_slider,
            mo.md("**Presets**"),
            btn_preset_0db,
            btn_preset_ibm_fails,
            mo.md("<small><em>Click any spectrogram to play audio.</em></small>"),
        ],
        gap=0.18,
    ).style({"font-size": "0.80rem"})

    slide_13_ibm_demo = slide_frame(
        "Time-Frequency Masking",
        13,
        mo.vstack(
            [
                mo.md("### Demo: Ideal Binary Mask (IBM)"),
                mo.hstack([_grid_ibm, _sidebar_ibm], widths=[3.6, 1], align="stretch", gap=0.45).style(
                    {"flex": "1 1 0%", "min-height": "0", "overflow": "hidden"}
                ),
            ],
            gap=0.1,
        ).style({"flex": "1 1 0%", "min-height": "0", "height": "100%", "display": "flex", "flex-direction": "column"}),
    )
    slide_13_ibm_demo


@app.cell
def _(mo, slide_frame):
    slide_14_irm = slide_frame(
        "Time-Frequency Masking",
        14,
        mo.md(
            """
            ## Ideal Ratio Mask (IRM)

            - **Intuition:** Instead of a hard yes/no (*"keep or delete"*), the IRM asks: **"What fraction of the energy in bin $(k,n)$ comes from speech?"** and attenuates smoothly in $[0, 1]$<sup>1,2</sup>
            - **Definition** (Wang et al., 2014, Eq. 3)<sup>2</sup>:
              $$\\mathrm{IRM}(k, n) = \\left(\\frac{|S(k, n)|^2}{|S(k, n)|^2 + |N(k, n)|^2}\\right)^{\\beta}$$
            - **How it behaves:** Speech-dominated bins $\\to \\approx 1$; noise-dominated bins $\\to \\approx 0$; mixed bins receive a **proportional gain** tuned by $\\beta$ (empirically optimal at **$\\beta = 0.5$** for amplitudes)<sup>2</sup>
            - **Advantage:** Avoids abrupt gating (musical noise) and retains weak speech energy even under heavy noise<sup>2</sup>
            """
        ),
        refs=(
            "<sup>1</sup> S. Srinivasan, N. Roman, &amp; D. Wang (2006), <em>Speech Communication</em> 48(11), 1486–1501.<br/>"
            "<sup>2</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. II-C (Eq. 3)."
        ),
    )
    slide_14_irm


@app.cell
def _(
    beta_slider,
    btn_preset_0db,
    btn_preset_ibm_fails,
    clickable_2x2_grid,
    engine,
    get_ui_bump,
    mo,
    shared_gain_slider,
    shared_noise_menu,
    shared_state_token,
    shared_target_menu,
    slide_frame,
    threshold_slider,
):
    _ = (shared_state_token, get_ui_bump())
    engine.recompute_mask_signals(
        lc_db=float(threshold_slider.value),
        beta=float(beta_slider.value),
    )
    _panels_irm = engine.render_mask_panels(mode="irm")
    _grid_irm = clickable_2x2_grid(_panels_irm, engine.fs)

    _sidebar_irm = mo.vstack(
        [
            shared_target_menu,
            shared_noise_menu,
            shared_gain_slider,
            beta_slider,
            mo.md("**Presets**"),
            btn_preset_0db,
            btn_preset_ibm_fails,
            mo.md("<small><em>Click any spectrogram to play audio.</em></small>"),
        ],
        gap=0.18,
    ).style({"font-size": "0.80rem"})

    slide_15_irm_demo = slide_frame(
        "Time-Frequency Masking",
        15,
        mo.vstack(
            [
                mo.md("### Demo: Ideal Ratio Mask (IRM)"),
                mo.hstack([_grid_irm, _sidebar_irm], widths=[3.6, 1], align="stretch", gap=0.45).style(
                    {"flex": "1 1 0%", "min-height": "0", "overflow": "hidden"}
                ),
            ],
            gap=0.1,
        ).style({"flex": "1 1 0%", "min-height": "0", "height": "100%", "display": "flex", "flex-direction": "column"}),
    )
    slide_15_irm_demo


@app.cell
def _(mo, slide_frame):
    slide_16_demo_findings = slide_frame(
        "Results",
        16,
        mo.md(
            """
            ## Empirical Findings: Our Demo Evaluation

            - Under heavy noise - especially on short utterances (`speech`, 0.82 s) whose consonant energy falls below `0 dB` local SNR - **IBM (`LC=0`) zeroes out 91–99% of bins**, while **IRM (`β=0.5`) recovers intelligible speech**:

            | Demo Condition | Signal | Clean-Ref SNR | STOI<sup>1</sup> | PESQ (WB)<sup>2</sup> | Mask Activity |
            |---|---|---:|---:|---:|---:|
            | **`0 dB (Paper)`** (`separation` + Babble) | IBM / **IRM** | `+9.9` / `+8.9 dB` | `0.96` / **`0.96`** | `1.78` / **`2.20`** | `26.2%` / `0.36` |
            | **Max Noise** (`separation` + Babble, `−13.9 dB`) | IBM / **IRM** | `+3.0` / `+2.1 dB` | `0.76` / **`0.91`** | `1.05` / **`1.50`** | `9.3%` / `0.18` |
            | **`IBM Fails`** (`speech` 0.82 s + SSN, `−20.2 dB`) | Mixture | `−20.2 dB` | `0.45` | `1.03` | - |
            | **`IBM Fails`** (`speech` 0.82 s + SSN, `−20.2 dB`) | **IBM** (`LC=0`) | `+0.8 dB` | `0.63` | `1.04` | `1.3%` bins |
            | **`IBM Fails`** (`speech` 0.82 s + SSN, `−20.2 dB`) | **IRM** (`β=0.5`) | `−0.1 dB` | **`0.93`** | **`1.67`** | `0.06` mean |

            - **Key insight:** Higher clean-ref SNR does **not** guarantee higher intelligibility - IBM scores slightly higher SNR while collapsing in STOI & PESQ
            """
        ),
        refs=(
            "<sup>1</sup> C. H. Taal et al. (2011), IEEE TASLP 19(7), 2125–2136 (STOI ∈ [0, 1]). &nbsp;"
            "<sup>2</sup> A. W. Rix et al. (2001), ICASSP (ITU-T P.862.2 wideband PESQ, 16 kHz)."
        ),
        compact=True,
    )
    slide_16_demo_findings


@app.cell
def _(mo, slide_frame):
    slide_17_paper_findings = slide_frame(
        "Results",
        17,
        mo.md(
            """
            ## Empirical Findings: Wang et al. (2014) NN Study

            - **Experimental setup:** 16 kHz TIMIT speech + 5 noise types ($-5, 0, +5\\text{ dB}$ SNR); fixed 3-layer ReLU NN comparing **6 training targets**<sup>1</sup>
            - **Evaluation metrics:** **STOI** (intelligibility)<sup>2</sup>, **PESQ** (perceived quality)<sup>3</sup>, and **Target-based SNR** (NN estimation accuracy relative to the ideal target - $\\infty$ in our oracle demo)<sup>1</sup>
            - **Main conclusions:**
              1. **Masking targets (IRM, FFT-MASK) outperform direct spectral targets (FFT-MAG, GF-POW)** - bounded mixture-relative gains are easier to learn and more robust to prediction errors<sup>1</sup>
              2. **IRM achieves the best overall balance:** matches or exceeds IBM on intelligibility (STOI), closes IBM's quality gap (PESQ), and generalizes well to unseen noises<sup>1</sup>
            """
        ),
        refs=(
            "<sup>1</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. III–IV.<br/>"
            "<sup>2</sup> C. H. Taal et al. (2011), IEEE TASLP 19(7). &nbsp;"
            "<sup>3</sup> A. W. Rix et al. (2001), ICASSP."
        ),
    )
    slide_17_paper_findings


@app.cell
def _(mo, slide_frame):
    slide_18_outlook = slide_frame(
        "Outlook & Conclusion",
        18,
        mo.md(
            """
            ## Limitations, Future Work & Conclusion

            - **Limitations:** Ideal masks are **oracle** training targets<sup>1</sup>; real-valued masks retain noisy **mixture phase** $\\angle X(k,n)$, capping quality at low SNR<sup>1,2</sup>
            - **Future Work:** **Complex Ratio Masking (cIRM)** to jointly enhance magnitude and phase<sup>2</sup>; end-to-end time-domain & generative enhancement
            - **Summary:**
              1. **STFT** exposes local time-frequency structure that global FT hides
              2. **IBM** preserves speech patterns for intelligibility, but suffers hard-gating dropout under heavy noise<sup>1</sup>
              3. **IRM** ($\\beta = 0.5$) provides smooth attenuation, stays intelligible at extreme noise, and is a superior NN target<sup>1</sup>
            """
        ),
        refs=(
            "<sup>1</sup> Y. Wang, A. Narayanan, &amp; D. Wang (2014), IEEE/ACM TASLP 22(12), Sec. V. &nbsp;"
            "<sup>2</sup> D. S. Williamson, Y. Wang, &amp; D. Wang (2016), IEEE/ACM TASLP 24(3), 483–492 (cIRM)."
        ),
    )
    slide_18_outlook


if __name__ == "__main__":
    app.run()
