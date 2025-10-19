import pandas as pd
import os
import re
from typing import Dict, Tuple

def clean_text(text: str) -> str:
    """
    Clean individual text entries

    Args:
        text: Input text to clean

    Returns:
        Cleaned text
    """
    if pd.isna(text) or not isinstance(text, str):
        return ""

    # Remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text.strip())

    # Remove special characters that might cause issues 
    # Keep basic punctuation but remove unusual characters
    text = re.sub(r'[^\w\s\.\,\!\?\;\:\'\"\-\(\)]', '', text)

    # Fix common encoding issues
    text = text.replace('"', '"').replace('"', '"')
    text = text.replace(''', "'").replace(''', "'")

    return text

def is_valid_sentence(text: str, min_length: int = 3, max_length: int = 500) -> bool:
    """
    Check if text is a valid sentence for translation

    Args:
        text: Text to validate
        min_length: Minimum sentence length (characters)
        max_length: Maximum sentence length (characters)

    Returns:
        True if text is valid for translation
    """
    if not text or len(text.strip()) == 0:
        return False

    # Check length constraints
    if len(text) < min_length or len(text) > max_length:
        return False

    # Check if it contains at least some letters
    if not re.search(r'[a-zA-Z]', text):
        return False

    # Check if it's mostly punctuation
    letter_count = len(re.findall(r'[a-zA-Z]', text))
    if letter_count / len(text) < 0.3:  # Less than 30% letters
        return False

    # Check for common non-sentence patterns
    non_sentence_patterns = [
        r'^\d+$',  # Only numbers
        r'^[^\w\s]+$',  # Only punctuation
        r'^(test|lorem|ipsum|placeholder)$',  # Common test text
        r'^(na|n/a|null|none|empty)$',  # Placeholder values
    ]

    for pattern in non_sentence_patterns:
        if re.match(pattern, text.lower().strip()):
            return False

    return True


def preprocess_dataset(df: pd.DataFrame, sentence_column: str, min_length: int = 3, max_length: int = 500) -> Tuple[pd.DataFrame, Dict]:
    """
    Main preprocessing function

    Args:
        df: Input dataframe
        sentence_column: Name of column containing sentences
        min_length: Minimum sentence length (characters)
        max_length: Maximum sentence length (characters)

    Returns:
        Tuple of (cleaned dataframe, statistics dictionary)
    """

    # Initialize stats
    stats = {
        'original_rows': len(df),
        'empty_removed': 0,
        'duplicates_removed': 0,
        'invalid_removed': 0,
        'too_short_removed': 0,
        'too_long_removed': 0,
        'final_rows': 0
    }

    # Step 1: Handle missing values
    original_len = len(df)
    df = df.dropna(subset=[sentence_column])
    df = df[df[sentence_column].astype(str).str.strip() != '']
    stats['empty_removed'] = original_len - len(df)

    # Step 2: Clean text
    df = df.copy()
    df[sentence_column] = df[sentence_column].astype(str).apply(clean_text)

    # Step 3: Remove invalid sentences
    original_len = len(df)

    # Create masks for different filtering criteria
    valid_mask = df[sentence_column].apply(lambda x: is_valid_sentence(x, min_length, max_length))
    too_short_mask = df[sentence_column].str.len() < min_length
    too_long_mask = df[sentence_column].str.len() > max_length

    # Count removals by category
    stats['too_short_removed'] = too_short_mask.sum()
    stats['too_long_removed'] = too_long_mask.sum()
    stats['invalid_removed'] = (~valid_mask & ~too_short_mask & ~too_long_mask).sum()

    # Apply the filter
    df = df[valid_mask].copy()

    # Step 4: Remove duplicates
    original_len = len(df)
    df = df.drop_duplicates(subset=[sentence_column], keep='first')
    stats['duplicates_removed'] = original_len - len(df)

    # Step 5: Reset index
    df = df.reset_index(drop=True)

    # Final stats
    stats['final_rows'] = len(df)


    return df, stats

def generate_preprocessing_report(stats: Dict) -> str:
    """
    Generate a detailed preprocessing report

    Args:
        stats: Statistics dictionary from preprocessing

    Returns:
        Formatted report string
    """
    report = f"""
PREPROCESSING REPORT
{'=' * 50}
Original rows:           {stats['original_rows']:,}
Empty/null removed:      {stats['empty_removed']:,}
Too short removed:       {stats['too_short_removed']:,}
Too long removed:        {stats['too_long_removed']:,}
Invalid format removed:  {stats['invalid_removed']:,}
Duplicates removed:      {stats['duplicates_removed']:,}
{'=' * 50}
Final rows:              {stats['final_rows']:,}
Total removed:           {stats['original_rows'] - stats['final_rows']:,}
Reduction:               {((stats['original_rows'] - stats['final_rows']) / stats['original_rows'] * 100):.1f}%
    """
    return report

def preprocess_file(input_file: str, sentence_column: str = None, output_file: str = None,
                   min_length: int = 3, max_length: int = 500) -> pd.DataFrame:
    """
    Complete preprocessing pipeline for a CSV file

    Args:
        input_file: Path to input CSV file
        sentence_column: Name of column containing sentences (auto-detect if None)
        output_file: Path for output file (auto-generate if None)
        min_length: Minimum sentence length for filtering
        max_length: Maximum sentence length for filtering

    Returns:
        Preprocessed dataframe
    """

    # Load and preprocess data
    df = pd.read_csv(input_file)

    # Preprocess data
    df_clean, stats = preprocess_dataset(df, sentence_column, min_length, max_length)

    # Print preprocessing report
    print(generate_preprocessing_report(stats))

    # Save preprocessed dataset
    if output_file is None:
        base_name = os.path.splitext(input_file)[0]
        output_file = f"{base_name}_preprocessed.csv"

    df_clean.to_csv(output_file, index=False)

    return df_clean


if __name__ == "__main__":
    # Configuration
    INPUT_FILE = "ASLG_dataset_updated.csv"  
    SENTENCE_COLUMN = "text"  
    MIN_LENGTH = 2     
    MAX_LENGTH = 300   

    try:
        result_df = preprocess_file(
            input_file=INPUT_FILE,
            sentence_column=SENTENCE_COLUMN,
            min_length=MIN_LENGTH,
            max_length=MAX_LENGTH
        )

        print(f"Preprocessing complete! Check the '_preprocessed.csv' file.")

    except FileNotFoundError:
        print(f"Error: File '{INPUT_FILE}' not found. Please check the file path.")
    except Exception as e:
        print(f"Error: {str(e)}")