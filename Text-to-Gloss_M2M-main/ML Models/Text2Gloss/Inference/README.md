# ASL Gloss Inference Script:

This script provides a simple interface to use a pre-trained T5 model, fine-tuned for English-to-ASL gloss translation. It expects the fine-tuned model and tokenizer to be provided as a .zip archive. Upon the first run, it will automatically extract the model files to a specified directory, allowing subsequent runs to load the model directly without re-extraction.

## Requirements:
Ensure you have Python 3.8+ installed. All necessary Python packages can be installed via pip using the provided requirements.txt.

requirements.txt:

```
    pandas
    datasets
    transformers
    evaluate
    sacrebleu
    torch
    numpy<2
    sentencepiece
    protobuf
```

## Setup:
Before running the script, make sure that zipped model file, asl-gloss-t5-model.zip is in the same directory as the inference script (English2Gloss.py).

The asl-gloss-t5-model.zip file should contain the saved model weights (pytorch_model.bin or model.safetensors) and tokenizer files (tokenizer.json or spiece.model, config.json, etc.) in its root, or within a single top-level folder named asl-gloss-t5-model. The script handles both scenarios.

### Install Dependencies:

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage:
To translate a specific English sentence, pass it as a command-line argument. Always enclose the sentence in quotes if it contains spaces.

Example:
```
python English2Gloss.py "I am going to the store."
```

Example Output:
```
English: "I am going to the store."
ASL Gloss: "X-I BE GO TO STORE."
```

---------------------------------------------------------------------------------------------------------------------
## Attribution:
This project utilizes the English-ASL Gloss Parallel Corpus 2012 (ASLG-PC12) dataset for training the translation model. We extend our gratitude to the creators of this valuable resource.

### Paper Citation:
Achraf Othman and Zouhour Tmar. "English-ASL Gloss Parallel Corpus 2012: ASLG-PC12, The Second Release". Fourth International Conference On Information and Communication Technology and Accessibility (ICTA'13), Hammamet, Tunisia, October 24-26, 2013.

You can find more information about the dataset [here](https://achrafothman.net/site/english-asl-gloss-parallel-corpus-2012-aslg-pc12/).
