import zipfile
import os
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import sys

zip_file_name = "asl-gloss-t5-model.zip"
extracted_folder_name = "asl-gloss-t5-model"

# Model Loading
# T5 models typically save as pytorch_model.bin but if using `save_safetensors=True` during training, it might be model.safetensors
model_weight_file_1 = os.path.join(extracted_folder_name, "pytorch_model.bin")
model_weight_file_2 = os.path.join(extracted_folder_name, "model.safetensors") 

# Define a key tokenizer file to check for existence
tokenizer_file_1 = os.path.join(extracted_folder_name, "tokenizer.json") # For fast tokenizers
tokenizer_file_2 = os.path.join(extracted_folder_name, "spiece.model")   # For SentencePiece (T5 default legacy)

# --- Check if model and tokenizer files already exist ---
# We check for at least one model weight file AND one tokenizer file.
model_and_tokenizer_exist = (os.path.exists(model_weight_file_1) or os.path.exists(model_weight_file_2)) and \
                            (os.path.exists(tokenizer_file_1) or os.path.exists(tokenizer_file_2))

if not model_and_tokenizer_exist:
    # --- Unzip the model only if it's not already extracted ---
    print(f"Model and/or tokenizer files not found in '{extracted_folder_name}'. Unzipping '{zip_file_name}'...")

    # Create the destination directory if it doesn't exist
    os.makedirs(extracted_folder_name, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_file_name, 'r') as zip_ref:
            zip_contents = zip_ref.namelist()

            # Check if there's a single top-level directory in the zip
            if len(zip_contents) > 0 and zip_contents[0].endswith('/') and \
               len(zip_contents) > 1 and all(item.startswith(zip_contents[0]) for item in zip_contents[1:]):
                # If the zip contains a single folder at the root, extract its *contents*
                temp_extract_dir = "temp_model_extract"
                os.makedirs(temp_extract_dir, exist_ok=True)
                zip_ref.extractall(temp_extract_dir)

                actual_nested_folder = os.path.join(temp_extract_dir, zip_contents[0])

                for item in os.listdir(actual_nested_folder):
                    os.rename(os.path.join(actual_nested_folder, item), os.path.join(extracted_folder_name, item))

                os.rmdir(actual_nested_folder)
                os.rmdir(temp_extract_dir)
            else:
                # If contents are at the root of the zip, extract directly
                zip_ref.extractall(extracted_folder_name)

        print(f"'{zip_file_name}' unzipped to './{extracted_folder_name}' successfully.")

    except zipfile.BadZipFile:
        print(f"Error: '{zip_file_name}' is not a valid zip file or is corrupted. Please check the zip file.")
        sys.exit(1) # Exit if zip is bad
    except FileNotFoundError:
        print(f"Error: '{zip_file_name}' not found. Make sure it's in the correct directory.")
        sys.exit(1) # Exit if zip not found
    except Exception as e:
        print(f"An unexpected error occurred during unzipping: {e}")
        sys.exit(1) # Exit on other unzip errors
#else:
    #print(f"Model and tokenizer found in '{extracted_folder_name}'. Skipping unzip.")


model_path = extracted_folder_name 

#print(f"Loading tokenizer from {model_path}...")
try:
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    #print(f"Loading model from {model_path}...")
    model = T5ForConditionalGeneration.from_pretrained(model_path)
except Exception as e:
    print(f"Error loading model or tokenizer from '{model_path}'. It might be corrupted or incomplete. {e}")
    sys.exit(1) # Exit if loading fails

# Optional: Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
#print(f"Model moved to {device}.")

# Define the inference function
def translate_english_to_asl_gloss(text_input, max_length=128):
    input_text = "translate English to ASL gloss: " + text_input

    input_ids = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True
    ).input_ids

    input_ids = input_ids.to(device)

    generated_ids = model.generate(
        input_ids,
        max_length=max_length,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=2,
    )

    decoded_output = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return decoded_output

# --- Get input sentence from command-line argument ---
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python English2Gloss.py \"Your English sentence here.\"")
        print("\n--- Testing with default examples (no argument provided) ---")
        examples = [
            "I am going to the store.",
            "Try your sentence."
        ]
        for i, text in enumerate(examples):
            asl_gloss_output = translate_english_to_asl_gloss(text)
            print(f"Example {i+1}:")
            print(f"  English: \"{text}\"")
            print(f"  ASL Gloss: \"{asl_gloss_output}\"\n")
    else:
        english_sentence = sys.argv[1]
        print(f"\n--- Translating command-line argument ---")
        print(f"Input English Sentence: \"{english_sentence}\"")
        asl_gloss_output = translate_english_to_asl_gloss(english_sentence)
        print(f"Predicted ASL Gloss: \"{asl_gloss_output}\"\n")
