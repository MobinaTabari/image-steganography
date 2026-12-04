"""SteganoLab: Streamlit UI for the existing V2 steganography modules.

The interface is presentation-only; embedding, extraction and the saved SVM
are provided by the project's src package without changing their algorithms.
"""

from io import BytesIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st
from PIL import Image

from src.embedding import embed_message
from src.extraction import extract_message
from src.steganalysis import detect_hidden_message


st.set_page_config(
    page_title="SteganoLab | Image Steganography",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Decorative styling only; inference and extraction never depend on CSS.
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(ellipse at 80% -15%, #1B2049 0%, transparent 45%),
                    radial-gradient(ellipse at -20% 35%, #16132E 0%, transparent 38%),
                    #0B1020;
        color: #E9ECF5;
    }
    .block-container {max-width: 1110px; padding-top: 2.0rem; padding-bottom: 2.0rem;}
    [data-testid="stHeader"] {background: transparent;}
    .steg-hero {
        border: 1px solid #303653;
        border-radius: 22px;
        padding: 30px 33px;
        margin: 0 0 24px;
        background: linear-gradient(118deg, #1B213D 3%, #11182B 66%, #1B1938 100%);
        box-shadow: 0 16px 40px rgba(0, 0, 0, .13);
    }
    .steg-kicker {
        color: #C4B5FD; letter-spacing: 2.4px;
        font-size: 11px; font-weight: 750; text-transform: uppercase;
    }
    .steg-hero h1 {font-size: clamp(30px, 5vw, 49px); margin: 12px 0 10px; color: #F6F2FF;}
    .steg-hero h1 span {color: #C4B5FD;}
    .steg-hero p {font-size: 14px; color: #B3BBD4; line-height: 1.65; margin: 0;}
    .steg-chips {display:flex; flex-wrap:wrap; gap:8px; margin-top:20px;}
    .steg-chip {font-size:12px; border:1px solid #394064; border-radius:20px;
                padding:6px 11px; color:#CDD4EA; background:#242A47;}
    .stTabs [data-baseweb="tab-list"] {gap:22px; border-bottom:1px solid #303953;}
    .stTabs [data-baseweb="tab"] {font-weight:650; color:#ADB6D3; padding:12px 4px;}
    .stTabs [aria-selected="true"] {color:#D4C4FF !important;}
    [data-testid="stVerticalBlockBorderWrapper"] > div {border-radius:17px;}
    [data-testid="stMetric"] {background:#1B2440; border:1px solid #303B5C;
                                padding:16px 17px; border-radius:15px;}
    [data-testid="stMetricValue"] {color:#E4DAFF; font-size:31px;}
    [data-testid="stFileUploaderDropzone"] {background:#1B233B; border:1px dashed #5B568E;
                                              border-radius:14px;}
    .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
        border-radius:11px; font-weight:700;
        background: linear-gradient(110deg, #9B82F1, #BA81E6);
        color:#0B1020; border:none;
    }
    .stButton > button[kind="primary"]:hover,
    .stDownloadButton > button[kind="primary"]:hover {
        color:#0B1020; background:#C4B5FD;
    }
    [data-testid="stAlert"] {border-radius:12px;}
    .steg-section {color:#C4B5FD; letter-spacing:1.5px; font-weight:750;
                   font-size:11px; text-transform:uppercase; margin-bottom:5px;}
    .steg-footnote {color:#9BA8C5; font-size:12px; line-height:1.6;}
    /* Compact, readable score visualization. It is NOT a probability bar. */
    .steg-prediction-row {display:flex; align-items:center; gap:10px; margin:6px 0 14px;}
    .steg-status {font-size:14px; font-weight:800; border-radius:999px;
                  border:1px solid #474064; padding:6px 12px;}
    .steg-status-stego {background:#302348; border-color:#7459B3; color:#DCCAFF;}
    .steg-status-cover {background:#17283B; border-color:#41627A; color:#94D8F0;}
    .steg-axis-title {color:#D7DBEE; font-size:13px; font-weight:650; margin:12px 0 8px;}
    .steg-axis {position:relative; height:15px; border-radius:999px;
                background:linear-gradient(90deg,#31536B 0%,#22304A 50%,#5F417D 100%);
                border:1px solid #4C5275; margin:15px 5px 4px;}
    .steg-axis-zero {position:absolute; left:50%; top:-7px; width:2px; height:28px;
                     transform:translateX(-50%); background:#F1F4FF; z-index:2;}
    .steg-axis-fill {position:absolute; top:2px; height:9px; border-radius:999px;
                     opacity:.9; z-index:1;}
    .steg-axis-marker {position:absolute; top:-7px; width:20px; height:28px;
                       border:3px solid #F2E9FF; border-radius:9px;
                       transform:translateX(-50%); box-shadow:0 0 12px #9978CF; z-index:3;}
    .steg-axis-labels {display:flex; justify-content:space-between; margin:10px 0 0;
                       color:#B2BDD7; font-size:12px;}
    .steg-axis-note {color:#A3B0CE; font-size:12px; line-height:1.6; margin-top:10px;}
    .steg-validation {border:1px solid #303B5C; background:#151C32;
                      border-radius:14px; padding:16px 18px;}
    .steg-val-group {margin:13px 0 18px;}
    .steg-val-head {display:flex; justify-content:space-between; color:#DDE2F5;
                    font-size:13px; margin:0 0 5px;}
    .steg-bar-track {height:9px; background:#293148; border-radius:999px; overflow:hidden;}
    .steg-bar {height:100%; border-radius:999px;}
    .steg-bar-seq {background:#B5A0F8;}
    .steg-bar-prng {background:#F0A1CF;}
    @media (max-width: 700px) {
        .steg-hero {padding:22px 20px;}
        .block-container {padding-top:1.0rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="steg-hero">
      <div class="steg-kicker">🔐 &nbsp; Image Steganography · Research System</div>
      <h1>Stegano<span>Lab</span></h1>
      <p>Hide messages in images, detect statistical traces, and recover verified V2 payloads.</p>
      <div class="steg-chips">
        <span class="steg-chip">Sequential 1-bit LSB</span>
        <span class="steg-chip">PRNG-based LSB</span>
        <span class="steg-chip">SVM Steganalysis</span>
        <span class="steg-chip">V2 · CRC32</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def clear_stego() -> None:
    st.session_state.pop("stego_data", None)


def clear_analysis() -> None:
    st.session_state.pop("analysis_data", None)


def display_score(value: object) -> str:
    """Display the SVM decision value without implying it is a probability."""
    try:
        return f"{float(value):+.4f}"
    except (TypeError, ValueError):
        return str(value) if value is not None else "N/A"


def show_svm_decision_dashboard(prediction: object, raw_score: object) -> None:
    """Render a decision-boundary indicator, never a probability estimate.

    Numeric position on the track is purely a visual axis around zero.
    The axis scale expands to include the observed score, if necessary.
    """
    label = "Stego" if str(prediction).strip().lower() == "stego" else "Cover"
    style = "steg-status-stego" if label == "Stego" else "steg-status-cover"
    st.markdown(
        f'<div class="steg-prediction-row"><span class="steg-status {style}">'
        f'{label}</span><span class="steg-footnote">SVM classification</span></div>',
        unsafe_allow_html=True,
    )
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        st.caption("Decision score is unavailable.")
        return
    if not math.isfinite(score):
        st.caption("Decision score is unavailable.")
        return

    # Equal distances to zero are shown with equal distances on either side.
    # Axis endpoints may expand; positions are not probabilities.
    limit = max(5.0, math.ceil(abs(score) + 0.5))
    position = 50.0 + 50.0 * score / limit
    position = min(98.0, max(2.0, position))
    start = min(50.0, position)
    span = abs(position - 50.0)
    fill = "#B5A0F8" if score >= 0 else "#7BD3E8"

    st.markdown(
        f'<div class="steg-axis-title">Decision score: {score:+.4f}</div>'
        f'<div class="steg-axis">'
        f'<div class="steg-axis-fill" style="left:{start:.2f}%;width:{span:.2f}%;'
        f'background:{fill};"></div>'
        f'<div class="steg-axis-zero"></div>'
        f'<div class="steg-axis-marker" style="left:{position:.2f}%;"></div>'
        f'</div>'
        f'<div class="steg-axis-labels"><span>Cover (−{limit:g})</span>'
        f'<span>Boundary: 0</span><span>Stego (+{limit:g})</span></div>'
        '<div class="steg-axis-note">The marker shows the raw SVM decision function. '
        'It is <strong>not</strong> a confidence percentage. '
        'The displayed axis can expand for large scores.</div>',
        unsafe_allow_html=True,
    )


def show_independent_validation() -> None:
    """Show descriptive results from the frozen, separate UCID evaluation."""
    st.caption(
        "Independent UCID evaluation: 100 original cover sources and "
        "600 generated stego variants (700 evaluated images total). "
        "These figures are dataset-level results, not per-image confidence."
    )
    a, b, c, d = st.columns(4)
    a.metric("Balanced accuracy", "84.17%")
    b.metric("Overall accuracy", "76.43%")
    c.metric("Cover false-positive rate", "5.00%")
    d.metric("Macro F1", "0.6887")

    st.markdown("**Stego detection rate by embedding method and payload**")
    st.caption("Each bar is based on 100 stego samples from independent source images.")
    entries = [
        ("5% payload", 62, 17),
        ("15% payload", 97, 73),
        ("30% payload", 98, 93),
    ]
    rows = ['<div class="steg-validation">']
    for payload, sequential, prng in entries:
        rows.append(f'<div class="steg-val-group"><div class="steg-section">{payload}</div>')
        for method_label, value, class_name in (
            ("Sequential LSB", sequential, "steg-bar-seq"),
            ("PRNG-based LSB", prng, "steg-bar-prng"),
        ):
            rows.append(
                f'<div class="steg-val-head"><span>{method_label}</span>'
                f'<strong>{value}%</strong></div>'
                f'<div class="steg-bar-track"><div class="steg-bar {class_name}" '
                f'style="width:{value}%;"></div></div>'
            )
        rows.append('</div>')
    rows.append('</div>')
    st.markdown(''.join(rows), unsafe_allow_html=True)
    st.caption(
        "The model is much less sensitive to PRNG with 5% payload. "
        "Evaluated on 256×256 RGB PNGs under the project's synthetic V2 LSB scheme; "
        "results may not generalize to arbitrary images or other steganography techniques."
    )


hide_tab, analyze_tab = st.tabs(["✦  Hide Message", "⌕  Detect & Extract"])

with hide_tab:
    st.subheader("Embed a secret message")
    st.caption("Choose a cover image and create a lossless PNG containing a V2 message.")

    settings_col, preview_col = st.columns([1.18, 0.82], gap="large")
    with settings_col:
        with st.container(border=True):
            st.markdown('<div class="steg-section">01 / Message settings</div>', unsafe_allow_html=True)
            cover = st.file_uploader(
                "Upload a cover image", type=["png", "jpg", "jpeg"],
                key="cover_upload", on_change=clear_stego,
            )
            message = st.text_area(
                "Secret message (UTF-8)", key="secret_message", on_change=clear_stego,
                placeholder="Write your secret message here...",
                height=120,
            )
            method = st.radio(
                "Embedding method", options=["sequential", "prng"],
                format_func=lambda value: (
                    "Sequential LSB" if value == "sequential" else "PRNG-based LSB"
                ),
                horizontal=True, key="embed_method", on_change=clear_stego,
            )
            seed = None
            if method == "prng":
                seed = int(st.number_input(
                    "PRNG seed (keep this for extraction)",
                    value=12345, step=1, key="embed_seed", on_change=clear_stego,
                ))
            embed_clicked = st.button(
                "🔐  Embed Message", type="primary", key="embed_button",
            )

    with preview_col:
        with st.container(border=True):
            st.markdown('<div class="steg-section">02 / Cover preview</div>', unsafe_allow_html=True)
            if cover is not None:
                st.image(cover, width=355, caption="Original cover image")
            else:
                st.info("Upload a cover image to preview it here.")
            st.caption("Output is saved as PNG to preserve the embedded LSBs.")

    if embed_clicked:
        clear_stego()
        if cover is None:
            st.warning("Upload a cover image first.")
        elif not message:
            st.warning("Enter a non-empty secret message.")
        else:
            try:
                with TemporaryDirectory() as directory:
                    temp = Path(directory)
                    suffix = Path(cover.name).suffix.lower()
                    input_path = temp / f"cover{suffix}"
                    output_path = temp / "stego.png"
                    input_path.write_bytes(cover.getvalue())
                    embed_message(
                        input_path, message, output_path=output_path,
                        method=method, seed=seed,
                    )
                    st.session_state["stego_data"] = output_path.read_bytes()
                st.success("Secret message embedded successfully.")
            except (OSError, ValueError, TypeError) as error:
                st.error(f"Embedding failed: {error}")

    if "stego_data" in st.session_state:
        st.markdown("#### Image comparison")
        cover_result_col, stego_result_col = st.columns(2, gap="medium")
        with cover_result_col:
            with st.container(border=True):
                st.markdown("**Original cover**")
                if cover is not None:
                    st.image(cover, width=405)
        with stego_result_col:
            with st.container(border=True):
                st.markdown("**Generated Stego PNG**")
                st.image(st.session_state["stego_data"], width=405)

        st.download_button(
            "⬇  Download Stego PNG",
            data=st.session_state["stego_data"],
            file_name="stego.png", mime="image/png", key="download_stego",
            type="primary",
        )
        if method == "prng":
            st.info("Save the PRNG seed. The same seed is required for message extraction.")

with analyze_tab:
    st.subheader("Detect and recover a hidden message")
    st.caption("The SVM prediction is statistical. V2 extraction is checked separately using CRC32.")

    input_col, image_col = st.columns([1.18, 0.82], gap="large")
    with input_col:
        with st.container(border=True):
            st.markdown('<div class="steg-section">01 / Analysis input</div>', unsafe_allow_html=True)
            suspect = st.file_uploader(
                "Upload a PNG image", type=["png"],
                key="suspect_upload", on_change=clear_analysis,
            )
            supplied_seed = st.text_input(
                "PRNG seed (leave empty for Sequential / unknown seed)",
                key="extract_seed", on_change=clear_analysis,
            )
            analyze_clicked = st.button(
                "⌕  Detect & Extract", type="primary", key="analyze_button",
            )

    with image_col:
        with st.container(border=True):
            st.markdown('<div class="steg-section">02 / Image preview</div>', unsafe_allow_html=True)
            if suspect is not None:
                st.image(suspect, width=355, caption="Image to analyze")
            else:
                st.info("Upload a PNG to inspect its contents.")
            st.caption("SVM: validated for 256 × 256 RGB PNG images only.")

    if analyze_clicked:
        clear_analysis()
        if suspect is None:
            st.warning("Upload a PNG image first.")
        else:
            try:
                seed_value = int(supplied_seed.strip()) if supplied_seed.strip() else None
            except ValueError:
                st.error("PRNG seed must be an integer.")
            else:
                try:
                    uploaded_bytes = suspect.getvalue()
                    with Image.open(BytesIO(uploaded_bytes)) as image:
                        if image.format != "PNG":
                            raise ValueError("Please upload a valid PNG image.")
                        image_size = image.size
                        image_mode = image.mode

                    with TemporaryDirectory() as directory:
                        target = Path(directory) / "uploaded.png"
                        target.write_bytes(uploaded_bytes)
                        analysis = {"ml": None, "ml_notice": None, "extraction": None}

                        # Keep the trained model's original validated input scope.
                        if image_size == (256, 256) and image_mode == "RGB":
                            try:
                                analysis["ml"] = detect_hidden_message(target)
                            except (OSError, ValueError, KeyError) as error:
                                analysis["ml_notice"] = f"ML detection unavailable: {error}"
                        else:
                            analysis["ml_notice"] = (
                                "SVM detection requires a 256x256 RGB PNG. "
                                "V2 message extraction will still be attempted."
                            )

                        # The SVM prediction never blocks an extraction attempt.
                        try:
                            recovered = extract_message(target, seed=seed_value)
                            analysis["extraction"] = {
                                "verified": bool(recovered.get("crc32_verified")),
                                "method": recovered.get("method"),
                                "message": recovered.get("message", ""),
                            }
                        except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
                            analysis["extraction"] = {
                                "verified": False, "error": str(error),
                            }
                        except Exception as error:
                            # Domain-specific extraction exceptions may be defined separately.
                            analysis["extraction"] = {
                                "verified": False,
                                "error": f"{type(error).__name__}: {error}",
                            }

                    st.session_state["analysis_data"] = analysis
                except (OSError, ValueError) as error:
                    st.error(f"Cannot analyze image: {error}")

    if "analysis_data" in st.session_state:
        result = st.session_state["analysis_data"]
        st.markdown("#### Analysis results")
        ml_col, extraction_col = st.columns(2, gap="medium")

        with ml_col:
            with st.container(border=True):
                st.markdown('<div class="steg-section">01 / Statistical ML detection</div>', unsafe_allow_html=True)
                if result["ml"] is not None:
                    prediction = result["ml"].get("prediction", "Unknown")
                    score = result["ml"].get("decision_score")
                    show_svm_decision_dashboard(prediction, score)
                else:
                    st.info(result["ml_notice"] or "ML detection is unavailable.")

        with extraction_col:
            with st.container(border=True):
                st.markdown('<div class="steg-section">02 / Verified V2 extraction</div>', unsafe_allow_html=True)
                extracted = result["extraction"]
                if extracted and extracted.get("verified"):
                    st.success("CRC32 verified · V2 message recovered")
                    method_name = str(extracted.get("method") or "Unknown").upper()
                    st.metric("Embedding method", method_name)
                else:
                    st.warning("No verified V2 message was recovered.")
                    if extracted and extracted.get("error"):
                        st.caption(extracted["error"])

        extracted = result["extraction"]
        if extracted and extracted.get("verified"):
            with st.container(border=True):
                st.markdown('<div class="steg-section">03 / Recovered message</div>', unsafe_allow_html=True)
                recovered_text = extracted.get("message", "")
                st.text_area(
                    "Recovered UTF-8 message", value=recovered_text,
                    height=150, disabled=True,
                )
                st.download_button(
                    "⬇  Download recovered text", data=recovered_text.encode("utf-8"),
                    file_name="recovered_message.txt", mime="text/plain; charset=utf-8",
                    key="download_recovered",
                )

with st.expander("📊 Model dashboard · independent validation & limitations"):
    show_independent_validation()

    st.markdown(
        "**Extraction is a separate test:** The V2 header, correct PRNG seed "
        "(when used), and CRC32 check determine whether a valid message "
        "is recovered. A failed extraction does not automatically "
        "invalidate an ML prediction.\n\n"
        "**Security note:** CRC32 checks accidental corruption; "
        "it does not provide encryption or cryptographic authentication. "
        "PRNG-based LSB is not encryption."
    )


st.divider()
st.markdown(
    '<div class="steg-footnote">SteganoLab · Undergraduate research demo · '
    'Sequential LSB / PRNG / SVM / CRC32 · Save stego images as lossless PNG.</div>',
    unsafe_allow_html=True,
)
