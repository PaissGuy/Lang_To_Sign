import zipfile
import os
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import streamlit as st
from GlossToVideo import VideoLookup
import pathlib
import base64
import locale
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))

zip_file_name = os.path.join(current_dir, "Data", "asl-gloss-t5-model.zip")
extracted_folder_name = os.path.join(current_dir, "Data", "asl-gloss-t5-model")

# Paths
model_weight_file_1 = os.path.join(extracted_folder_name, "pytorch_model.bin")
model_weight_file_2 = os.path.join(extracted_folder_name, "model.safetensors")
tokenizer_file_1 = os.path.join(extracted_folder_name, "tokenizer.json")
tokenizer_file_2 = os.path.join(extracted_folder_name, "spiece.model")

# --- Check if model + tokenizer exist ---
model_and_tokenizer_exist = all([
    os.path.exists(os.path.join(extracted_folder_name, "config.json")),
    os.path.exists(model_weight_file_1) or os.path.exists(model_weight_file_2),
    os.path.exists(tokenizer_file_1) or os.path.exists(tokenizer_file_2)
])

if not model_and_tokenizer_exist:
    st.info("Extracting ASL Gloss model… please wait.")
    os.makedirs(extracted_folder_name, exist_ok=True)
    try:
        # UNIVERSAL ZIP EXTRACTION WITH ENCODING HANDLING
        with zipfile.ZipFile(zip_file_name, 'r') as zip_ref:
            # Extract each file with proper encoding handling for cross-platform compatibility
            for file_info in zip_ref.infolist():
                try:
                    # First try: standard extraction
                    zip_ref.extract(file_info, extracted_folder_name)
                except (UnicodeDecodeError, OSError) as e:
                    # Handle encoding issues in filenames (common in cross-platform scenarios)
                    try:
                        # Try CP437 (common in zip files) to UTF-8
                        file_info.filename = file_info.filename.encode('cp437').decode('utf-8')
                        zip_ref.extract(file_info, extracted_folder_name)
                    except:
                        try:
                            # Fallback to Latin-1
                            file_info.filename = file_info.filename.encode('cp437').decode('latin-1', errors='replace')
                            zip_ref.extract(file_info, extracted_folder_name)
                        except:
                            # Final fallback: safe filename
                            original_name = file_info.filename
                            safe_name = "".join(c for c in original_name if c not in '<>:"/\\|?*' or os.path.sep in c)
                            if not safe_name.strip():
                                safe_name = f"file_{abs(hash(original_name)) % 10000}"
                            file_info.filename = safe_name
                            zip_ref.extract(file_info, extracted_folder_name)
        
        # Flatten directory structure if needed (cross-platform compatible)
        contents = []
        try:
            contents = os.listdir(extracted_folder_name)
        except OSError as e:
            st.warning(f"Could not list directory contents: {e}")
        
        if len(contents) == 1:
            inner_folder = os.path.join(extracted_folder_name, contents[0])
            if os.path.isdir(inner_folder):
                try:
                    inner_contents = os.listdir(inner_folder)
                    for f in inner_contents:
                        try:
                            src = os.path.join(inner_folder, f)
                            dst = os.path.join(extracted_folder_name, f)
                            if not os.path.exists(dst):
                                os.rename(src, dst)
                        except OSError as e:
                            st.warning(f"Could not move file {f}: {e}")
                    # Clean up empty directory
                    try:
                        os.rmdir(inner_folder)
                    except OSError:
                        pass  # Directory not empty, leave it
                except OSError as e:
                    st.warning(f"Could not process inner folder: {e}")

        st.success("Model extracted successfully!")
        
    except Exception as e:
        st.error(f"Error extracting model: {e}")
        st.info("Please ensure the zip file is not corrupted and you have proper file permissions.")


def video_to_base64(video_file_path):
    try:
        with open(video_file_path, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode("utf-8")
    except Exception as e:
        st.error(f"Error reading video file: {e}")
        return None


@st.cache_resource(show_spinner="Loading Gloss To Video files…")
def get_video_lookup_instance():
    return VideoLookup()

lookup_ins = get_video_lookup_instance()
model_path = extracted_folder_name

# --- Load model + tokenizer with universal error handling ---
@st.cache_resource(show_spinner="Loading ASL Gloss model…")
def load_model():
    tokenizer = None
    
    try:
        # Primary loading method
        tokenizer = T5Tokenizer.from_pretrained(model_path)
    except (UnicodeDecodeError, OSError, ValueError) as e:
        st.warning(f"Primary loading method failed: {e}")
        try:
            # Fallback: without fast tokenizer
            tokenizer = T5Tokenizer.from_pretrained(model_path, use_fast=False)
        except Exception as e2:
            st.warning(f"Fallback loading failed: {e2}")
            try:
                # Manual loading as last resort
                vocab_file = os.path.join(model_path, "spiece.model")
                tokenizer_config_file = os.path.join(model_path, "tokenizer_config.json")
                
                if os.path.exists(vocab_file):
                    tokenizer = T5Tokenizer(vocab_file=vocab_file, tokenizer_file=tokenizer_config_file)
                else:
                    raise FileNotFoundError("Vocabulary file not found")
            except Exception as e3:
                st.error(f"All loading methods failed: {e3}")
                raise
    
    try:
        model = T5ForConditionalGeneration.from_pretrained(model_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        return tokenizer, model, device
    except Exception as e:
        st.error(f"Error loading model: {e}")
        raise

try:
    tokenizer, model, device = load_model()
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Critical error: Could not load model. Error: {e}")
    st.info(f"Please check if model files exist in: {extracted_folder_name}")
    st.stop()

# --- Inference function ---
def translate_english_to_asl_gloss(text_input, max_length=128):
    try:
        input_text = "translate English to ASL gloss: " + text_input

        input_ids = tokenizer(
            input_text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding=True
        ).input_ids.to(device)

        generated_ids = model.generate(
            input_ids,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=2,
        )
        return tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    except Exception as e:
        st.error(f"Translation error: {e}")
        return None

# --- Streamlit UI ---
st.subheader("Enter an English sentence:")
text_input = st.text_area("Enter English sentence:", height=40, label_visibility="collapsed")

if st.button("Translate"):
    if text_input.strip():
        gloss = translate_english_to_asl_gloss(text_input.strip())
        if gloss is None:
            st.error("Translation failed. Please try again.")
            st.stop()
            
        gloss_list = gloss.split(" ")
        
        with st.spinner("Generating video..."):
            try:
                video_path = lookup_ins.run_local_lookup(gloss_list)
                if video_path and os.path.exists(video_path):
                    video_b64 = video_to_base64(video_path)
                    
                    if video_b64:
                        st.markdown("### 🎥 Video Output")
                        st.markdown(
                            f"""
                                <video width="800" height="450" controls>
                                    <source src="data:video/mp4;base64,{video_b64}" type="video/mp4">
                                    Your browser does not support the video tag.
                                </video>
                                """,
                            unsafe_allow_html=True
                        )
                    else:
                        st.warning("Could not load video content.")
                else:
                    st.warning("No matching videos found for this gloss.")
            except Exception as e:
                st.error(f"Video generation error: {e}")
        
        st.markdown("### 📝 Translation Result")
        st.success(gloss)
    else:
        st.warning("Please enter a sentence to translate.")
        