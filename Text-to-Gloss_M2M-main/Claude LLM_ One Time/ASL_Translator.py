import pandas as pd
import anthropic
import os
import time
from typing import List
from datetime import datetime


def translate_to_asl_gloss(sentences: List[str], api_key: str, model: str = "claude-sonnet-4-20250514") -> List[str]:
    """
    Translate a batch of English sentences to ASL gloss using Claude API

    Args:
        sentences: List of English sentences to translate
        api_key: Anthropic API key
        model: Claude model to use

    Returns:
        List of ASL gloss translations
    """
    try:
        client = anthropic.Anthropic(api_key=api_key)

        # Create the prompt for batch translation
        sentences_text = "\n".join([f"{i+1}. {sentence}" for i, sentence in enumerate(sentences)])

        prompt = f"""You are an expert ASL linguist and translator. Convert the following English sentences to authentic ASL gloss format, following natural ASL grammar and structure.

CORE ASL GLOSS RULES:
- Use CAPITAL LETTERS for all signs
- Follow Time-Topic-Comment (TTC) structure: [TIME] [TOPIC] [COMMENT]
- Subject-Object-Verb (SOV) order when appropriate
- Time markers at the beginning of sentences
- For questions, WH-words typically come at the end
- Topic establishment with _t marker when needed
- Omit articles (a, an, the) and unnecessary linking verbs
- Omit linking verbs (am, is, are) when understood from context
- Show spatial relationships and directional information


ADVANCED ASL GRAMMAR:
- Time-Topic-Comment: [TIME] [TOPIC] [COMMENT] - primary ASL sentence structure
- Topic establishment: Use _t marker and pause (represented by comma)
- Classifiers: Use CL: notation (e.g., CL:1 for people, CL:3 for vehicles)
- Directional verbs: Show direction with subscripts (e.g., GIVE₁→₂ means "I give to you")
- Non-manual markers: Use appropriate notation:
  * _q for yes/no questions
  * _wh for WH-questions
  * _neg for negation
  * _t for topics
  * _rh for rhetorical questions
- Plural: Use PLURAL or reduplication notation
- Fingerspelling: Use #WORD for spelled words
- Pointing: Use IX (index) for pronouns and deixis (IX-me, IX-you, IX-₃)

QUESTION STRUCTURES:
- Yes/No questions: Raised eyebrows, sentence + _q
- WH-questions: WH-word typically at end + _wh
- Rhetorical questions: Use _rh notation

TEMPORAL ASPECTS:
- Past: FINISH, PAST, or time markers
- Future: WILL, FUTURE, or time markers
- Ongoing: NOW, CONTINUE, or aspectual markers

EXAMPLES:
English: "I will give you the book tomorrow."
ASL: TOMORROW BOOK, IX-me GIVE₁→₂ (Time-Topic-Comment)

English: "Where did you go yesterday?"
ASL: YESTERDAY YOU GO WHERE _wh

English: "The red car is fast."
ASL: CAR RED _t, FAST (Topic-Comment structure)

English: "Last week I bought a new house."
ASL: LAST-WEEK HOUSE NEW _t, IX-me BUY (Time-Topic-Comment)

Now translate these sentences with authentic ASL structure:

{sentences_text}

Provide ONLY the ASL gloss translations, numbered correspondingly:
1. [ASL_GLOSS_HERE]
2. [ASL_GLOSS_HERE]
etc.

Ensure translations reflect natural ASL grammar, not English word order."""

        message = client.messages.create(
            model=model,
            max_tokens=4000,
            temperature=0.1,  # Low temperature for consistent translations
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        # Parse the response
        response_text = message.content[0].text
        translations = parse_batch_response(response_text, len(sentences))

        return translations

    except Exception as e:
        # Return empty translations on error
        return ["ERROR: Translation failed"] * len(sentences)

def parse_batch_response(response: str, expected_count: int) -> List[str]:
    """
    Parse the Claude API response to extract individual translations

    Args:
        response: Raw response text from Claude
        expected_count: Number of translations expected

    Returns:
        List of parsed translations
    """
    try:
        lines = response.strip().split('\n')
        translations = []

        for line in lines:
            line = line.strip()
            if line and any(line.startswith(f"{i}.") for i in range(1, expected_count + 1)):
                # Remove the number prefix
                translation = line.split('.', 1)[1].strip()
                translations.append(translation)

        # Ensure we have the right number of translations
        while len(translations) < expected_count:
            translations.append("ERROR: Missing translation")

        return translations[:expected_count]

    except Exception as e:
        return ["ERROR: Parse failed"] * expected_count

def translate_dataset(input_file: str, api_key: str, sentence_column: str = None,
                     output_file: str = None, batch_size: int = 10,
                     delay_between_batches: float = 1.0, save_progress: bool = True,
                     chunk_size: int = 1000):
    """
    Translate a preprocessed dataset to ASL gloss

    Args:
        input_file: Path to preprocessed CSV file
        api_key: Anthropic API key
        batch_size: Number of sentences to translate in one API call
        delay_between_batches: Seconds to wait between API calls
        save_progress: Whether to save progress incrementally
        chunk_size: Number of rows per processing chunk

    Returns:
        Dataframe with translations
    """
    # Load dataset
    df = pd.read_csv(input_file)
    df = df.drop(columns=["gloss"], errors="ignore")

    # Add ASL gloss column if it doesn't exist
    if 'asl_gloss' not in df.columns:
        df['asl_gloss'] = ''

    # Process in chunks
    total_rows = len(df)
    processed_rows = 0

    start_time = datetime.now()

    for chunk_start in range(0, total_rows, chunk_size):
        chunk_end = min(chunk_start + chunk_size, total_rows)
        # Process this chunk in batches
        for batch_start in range(chunk_start, chunk_end, batch_size):
            batch_end = min(batch_start + batch_size, chunk_end)

            # Get sentences for this batch
            batch_sentences = df.iloc[batch_start:batch_end][sentence_column].fillna('').astype(str).tolist()


            try:
                # Translate batch
                translations = translate_to_asl_gloss(batch_sentences, api_key)

                # Store translations
                df.iloc[batch_start:batch_end, df.columns.get_loc('asl_gloss')] = translations

                processed_rows += len(batch_sentences)

                # Calculate progress
                progress = (processed_rows / total_rows) * 100
                elapsed_time = datetime.now() - start_time
                avg_time_per_row = elapsed_time.total_seconds() / processed_rows
                estimated_remaining = (total_rows - processed_rows) * avg_time_per_row / 60


                # Save progress periodically
                if save_progress and processed_rows % (batch_size * 10) == 0:
                    progress_file = f"{os.path.splitext(output_file)[0]}_progress.csv"
                    df.to_csv(progress_file, index=False)


                # Delay between batches to respect rate limits
                time.sleep(delay_between_batches)

            except Exception as e:

                # Fill with error message
                df.iloc[batch_start:batch_end, df.columns.get_loc('asl_gloss')] = "ERROR: Translation failed"
                processed_rows += len(batch_sentences)

    # Save final results
    df.to_csv(output_file, index=False)

    # Print final summary
    total_time = datetime.now() - start_time
    successful_translations = len(df[~df['asl_gloss'].str.contains('ERROR')])

    return df

def estimate_translation_cost(input_file: str, sentence_column: str = None, batch_size: int = 10):
    """
    Estimate cost for translating a dataset using Claude 4 Sonnet tiered pricing.
    """

    # Load and analyze dataset
    df = pd.read_csv(input_file)
    df = df.drop(columns=["gloss"], errors="ignore")
    
    if "gloss" in df.columns:
        df = df.drop(columns=["gloss"])
    num_sentences = len(df)

    # Calculate average sentence length in characters
    avg_length = df[sentence_column].str.len().mean()

    # Estimate tokens (1 token ≈ 4 characters)
    input_tokens_per_sentence = avg_length / 4
    output_tokens_per_sentence = input_tokens_per_sentence * 0.8

    # Calculate totals
    total_input_tokens = input_tokens_per_sentence * num_sentences
    total_output_tokens = output_tokens_per_sentence * num_sentences

    # Add prompt overhead
    prompt_overhead = 300 * (num_sentences // batch_size + 1)
    total_input_tokens += prompt_overhead

    # Determine input tier
    if total_input_tokens <= 200_000:
        input_rate = 3.0
    else:
        input_rate = 6.0

    # Determine output tier
    if total_output_tokens <= 200_000:
        output_rate = 15.0
    else:
        output_rate = 22.50

    # Calculate costs
    input_cost = (total_input_tokens / 1_000_000) * input_rate
    output_cost = (total_output_tokens / 1_000_000) * output_rate
    estimated_cost = input_cost + output_cost

    print(f"\nTRANSLATION COST ESTIMATION (Claude 4 Sonnet Tiered Pricing)")
    print(f"Dataset: {input_file}")
    print(f"Sentences: {num_sentences:,}")
    print(f"Avg sentence length: {avg_length:.1f} chars")
    print(f"Input tokens: {total_input_tokens:,.0f} (Rate: ${input_rate}/MTok)")
    print(f"Output tokens: {total_output_tokens:,.0f} (Rate: ${output_rate}/MTok)")
    print(f"Input cost: ${input_cost:.4f}")
    print(f"Output cost: ${output_cost:.4f}")
    print(f"Total estimated cost: ${estimated_cost:.4f}")
    print(f"Cost per sentence: ${estimated_cost/num_sentences:.6f}")

    return estimated_cost, num_sentences



def test_api_connection(api_key: str) -> bool:
    """
    Test if the API key works with a simple translation

    Args:
        api_key: Anthropic API key to test

    Returns:
        True if connection successful
    """
    try:
        test_sentences = ["Hello, how are you?"]
        result = translate_to_asl_gloss(test_sentences, api_key)

        if result[0].startswith("ERROR"):

            return False
        else:

            return True

    except Exception as e:
        return False

if __name__ == "__main__":
    INPUT_FILE = "ASLG_dataset_pre-processed_58k.csv"  # Path to preprocessed file
    API_KEY = "your-anthropic-api-key"  # Replace with your API key
    SENTENCE_COLUMN = "text"
    OUTPUT_FILE = "dataset_with_asl_translations.csv"  # Output file name

    # Processing parameters
    BATCH_SIZE = 5      # Translate 5 sentences per API call
    DELAY = 1.0         # Wait 1 second between API calls
    CHUNK_SIZE = 1000   # Process 1000 rows at a time

    print("=" * 60)
    print("ASL TRANSLATION")
    print("=" * 60)

    try:
        # Step 1: Test API connection
        print("Testing API connection...")
        if not test_api_connection(API_KEY):
            print("API test failed. Please check your API key.")
            #exit(1)

        # Step 2: Estimate cost
        estimated_cost, sentence_count = estimate_translation_cost(
            INPUT_FILE, SENTENCE_COLUMN, BATCH_SIZE
        )

        # Step 3: Ask for confirmation
        proceed = input(f"\nProceed with translation of {sentence_count:,} sentences "
                       f"(estimated cost: ${estimated_cost:.2f})? (y/n): ")

        if proceed.lower() == 'y':
            print("\n" + "=" * 50)
            print("STARTING TRANSLATION")
            print("=" * 50)

            result_df = translate_dataset(
                input_file=INPUT_FILE,
                api_key=API_KEY,
                sentence_column=SENTENCE_COLUMN,
                output_file=OUTPUT_FILE,
                batch_size=BATCH_SIZE,
                delay_between_batches=DELAY,
                chunk_size=CHUNK_SIZE,
                save_progress=True
            )

            print(f"\nTranslation complete! Check '{OUTPUT_FILE}' for results.")
        else:
            print("Translation cancelled.")

    except FileNotFoundError:
        print(f"Error: File '{INPUT_FILE}' not found. Please run preprocessing first.")
    except Exception as e:
        print(f"Error: {str(e)}")
