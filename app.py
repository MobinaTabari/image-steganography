"""Local Streamlit interface for the V2 image steganography project."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st
from PIL import Image

from src.embedding import embed_message
from src.extraction import extract_message
from src.steganalysis import detect_hidden_message


st.set_page_config(page_title="Image Steganography", page_icon="🔐", layout="centered")
st.title("🔐 Image Steganography System")
st.caption("Sequential 1-bit LSB · PRNG-based LSB · SVM Steganalysis · V2 / CRC32")


def clear_stego() -> None:
    st.session_state.pop("stego_data", None)


def clear_analysis() -> None:
    st.session_state.pop("analysis_data", None)


hide_tab, analyze_tab = st.tabs(["Hide Message", "Detect & Extract"])

with hide_tab:
    st.subheader("Embed a secret message")
    cover = st.file_uploader(
        "Upload a cover image", type=["png", "jpg", "jpeg"],
        key="cover_upload", on_change=clear_stego,
    )
    message = st.text_area(
        "Secret message (UTF-8)", key="secret_message", on_change=clear_stego,
        placeholder="Write your secret message here...",
    )
    method = st.radio(
        "Embedding method", options=["sequential", "prng"],
        format_func=lambda value: "Sequential LSB" if value == "sequential" else "PRNG-based LSB",
        horizontal=True, key="embed_method", on_change=clear_stego,
    )
    seed = None
    if method == "prng":
        seed = int(st.number_input(
            "PRNG seed (save this to extract later)",
            value=12345, step=1, key="embed_seed", on_change=clear_stego,
        ))

    if cover is not None:
        st.image(cover, caption="Cover image")

    if st.button("Embed Message", type="primary", key="embed_button"):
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
        st.image(st.session_state["stego_data"], caption="Generated stego PNG")
        st.download_button(
            "Download Stego PNG", data=st.session_state["stego_data"],
            file_name="stego.png", mime="image/png", key="download_stego",
        )
        if method == "prng":
            st.info("Keep the PRNG seed. The same seed is needed for extraction.")

with analyze_tab:
    st.subheader("Detect and recover a hidden message")
    suspect = st.file_uploader(
        "Upload a PNG image", type=["png"],
        key="suspect_upload", on_change=clear_analysis,
    )
    supplied_seed = st.text_input(
        "PRNG seed (leave empty for Sequential or unknown seed)",
        key="extract_seed", on_change=clear_analysis,
    )

    if suspect is not None:
        st.image(suspect, caption="Image to analyze")

    if st.button("Detect & Extract", type="primary", key="analyze_button"):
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

                        # The saved SVM was validated on 256x256 RGB PNG images.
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

                        # Never use the statistical SVM prediction to block extraction.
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
                            # Extraction modules can expose domain-specific exceptions.
                            analysis["extraction"] = {
                                "verified": False,
                                "error": f"{type(error).__name__}: {error}",
                            }

                    st.session_state["analysis_data"] = analysis
                except (OSError, ValueError) as error:
                    st.error(f"Cannot analyze image: {error}")

    if "analysis_data" in st.session_state:
        result = st.session_state["analysis_data"]
        st.markdown("#### Statistical ML detection")
        if result["ml"] is not None:
            st.write("Prediction:", result["ml"].get("prediction", "Unknown"))
            st.write("SVM decision score:", result["ml"].get("decision_score", "N/A"))
            st.caption("This is a statistical prediction, not proof of a hidden message.")
        else:
            st.info(result["ml_notice"] or "ML detection was not available.")

        st.markdown("#### Verified V2 extraction")
        extracted = result["extraction"]
        if extracted and extracted.get("verified"):
            st.success("CRC32 verified: a V2 message was recovered.")
            st.write("Method:", extracted.get("method", "Unknown"))
            st.text_area("Recovered message", value=extracted.get("message", ""), height=140)
        else:
            st.warning("No verified V2 message was recovered.")
            if extracted and extracted.get("error"):
                st.caption(extracted["error"])

st.divider()
st.caption("Local research demo. CRC32 detects accidental corruption but is not encryption or authentication.")
