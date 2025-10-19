# ASL Gloss Translation Model Training

This script leverages the Hugging Face transformers library to fine-tune a t5-small model for a sequence-to-sequence translation task: English to ASL (American Sign Language) Gloss. The goal is to enable the model to generate a textual representation of ASL signs (gloss) given an English input sentence. The notebook handles dataset loading, preprocessing, model training, and saving the fine-tuned model for later inference.

## Features
- **Dataset Integration:** Loads the ASLG-PC12 dataset directly from Hugging Face Hub.

- **Data Preprocessing:** Tokenizes and formats the dataset for T5 training.

- **Transfer Learning:** Utilizes the pre-trained t5-small model as a base.

- **GPU Acceleration:** Automatically leverages CUDA-enabled GPUs for faster training (if available).

- **Model Checkpointing:** Saves model checkpoints during training.

- **Model Saving:** Saves the final fine-tuned model and tokenizer to a local directory.

## Requirements:

```
pandas
datasets
transformers
torch
```

## Model Architecture
- **Base Model:** The script uses t5-small, a compact yet powerful T5 model from Google.

- **Tokenizer:** T5Tokenizer.from_pretrained(model_name, legacy=False) is used, which typically employs a SentencePiece tokenizer.

- **Model:** T5ForConditionalGeneration.from_pretrained(model_name) is the core model, suitable for sequence-to-sequence tasks like translation.


The T5 model, which stands for Text-to-Text Transfer Transformer, is a groundbreaking language model developed by **Google AI**. T5 uses an encoder-decoder structure, the encoder processes the input text, and the decoder generates the output text. We fine-tuned the model on ASLG dataset (English to ASL Gloss translation) using labeled and paired English/Gloss entries.

### Benefits of Using T5 in the Project (English to ASL Gloss Translation):
1. Unified Framework Simplifies Development:

- **Less Complexity** 
- **Streamlined Code**

2. Powerful Transfer Learning:

- **Pre-trained Knowledge:** T5 has been pre-trained on a vast amount of diverse text data. This means it already has a deep understanding of language structure, grammar, and semantics.

- **Faster Training & Better Performance:** We're not training a model from scratch. By fine-tuning a pre-trained T5, our model can converge faster and achieve higher performance with less task-specific data. This is crucial for tasks like ASL gloss, where large parallel corpora might be harder to acquire.

3. Scalability:

- T5 comes in various sizes (T5-Small, T5-Base, T5-Large, T5-3B, T5-11B). We started with t5-small, which is computationally efficient and suitable for initial experimentation or environments with limited resources. If we need even higher performance in the future, we can potentially scale up to a larger T5 model with more parameters, leveraging the same training pipeline.

4. Excellent for Sequence-to-Sequence Tasks:

- T5's encoder-decoder architecture is inherently well-suited for sequence-to-sequence tasks like machine translation ( English to ASL gloss ). It's designed to take an input sequence and generate an entirely new output sequence.

5. Robustness and Generalization:

- Due to its diverse pre-training, T5 tends to be quite robust and generalizes well to new, unseen inputs within the same task domain, provided it has been fine-tuned on a representative dataset.



## Training Results
The model was trained for 20 epochs. The table below shows the Training Loss and Validation Loss recorded at the end of each epoch:


<img src="Training_Resut_V2.png" alt="Training and Validation Loss over Epochs" width="400">

## Model Output

The fine-tuned model and tokenizer are zipped and saved into asl-gloss-t5-model.zip.



---------------------------------------------------------------------------------------------------------------------
## Attribution:
This project utilizes the English-ASL Gloss Parallel Corpus 2012 (ASLG-PC12) dataset for training the translation model. We extend our gratitude to the creators of this valuable resource.

### Paper Citation:
Achraf Othman and Zouhour Tmar. "English-ASL Gloss Parallel Corpus 2012: ASLG-PC12, The Second Release". Fourth International Conference On Information and Communication Technology and Accessibility (ICTA'13), Hammamet, Tunisia, October 24-26, 2013.

You can find more information about the dataset [here](https://achrafothman.net/site/english-asl-gloss-parallel-corpus-2012-aslg-pc12/).



