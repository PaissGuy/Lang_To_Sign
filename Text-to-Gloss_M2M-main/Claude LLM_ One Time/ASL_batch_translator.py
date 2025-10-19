import pandas as pd
import anthropic
import os
import time
import json
from typing import List, Dict
from datetime import datetime
import uuid


def create_batch_request(sentences: List[str], custom_id_prefix: str, model: str = "claude-sonnet-4-20250514") -> Dict:
    """
    Create a single batch request for ASL translation
    
    Args:
        sentences: List of English sentences to translate
        custom_id_prefix: Prefix for the custom_id
        model: Claude model to use
        
    Returns:
        Batch request dictionary
    """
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

    return {
        "custom_id": f"{custom_id_prefix}_{str(uuid.uuid4())[:8]}",
        "params": {
            "model": model,
            "max_tokens": 4000,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }
    }


def prepare_batch_data(df: pd.DataFrame, sentence_column: str, batch_size: int = 20) -> List[Dict]:
    """
    Prepare dataset for batch processing
    
    Args:
        df: DataFrame with sentences
        sentence_column: Column name containing sentences
        batch_size: Number of sentences per batch request
        
    Returns:
        List of batch requests
    """
    batch_requests = []
    
    for i in range(0, len(df), batch_size):
        batch_end = min(i + batch_size, len(df))
        batch_sentences = df.iloc[i:batch_end][sentence_column].fillna('').astype(str).tolist()
        batch_indices = list(range(i, batch_end))
        
        # Create custom_id that includes the row indices
        custom_id_prefix = f"batch_{i}_{batch_end-1}"
        
        request = create_batch_request(batch_sentences, custom_id_prefix)
        # Store the original indices for later mapping
        request['_batch_indices'] = batch_indices
        request['_batch_sentences'] = batch_sentences
        
        batch_requests.append(request)
    
    return batch_requests


def create_message_batch(client: anthropic.Anthropic, batch_requests: List[Dict]) -> str:
    """
    Create a message batch and return batch ID
    
    Args:
        client: Anthropic client
        batch_requests: List of batch requests
        
    Returns:
        Batch ID
    """
    # Remove our custom fields before sending
    clean_requests = []
    for req in batch_requests:
        clean_req = {
            "custom_id": req["custom_id"],
            "params": req["params"]
        }
        clean_requests.append(clean_req)
    
    try:
        batch = client.messages.batches.create(
            requests=clean_requests
        )
        return batch.id
    except Exception as e:
        print(f"Error creating batch: {e}")
        raise


def poll_batch_status(client: anthropic.Anthropic, batch_id: str, max_wait_minutes: int = 120) -> str:
    """
    Poll batch status until completion
    
    Args:
        client: Anthropic client
        batch_id: Batch ID to poll
        max_wait_minutes: Maximum time to wait
        
    Returns:
        Final batch status
    """
    start_time = datetime.now()
    
    while True:
        try:
            batch = client.messages.batches.retrieve(batch_id)
            status = batch.processing_status
            
            elapsed_minutes = (datetime.now() - start_time).total_seconds() / 60
            
            print(f"Batch {batch_id} status: {status} (elapsed: {elapsed_minutes:.1f}m)")
            
            if status == "ended":
                print(f"Batch completed! Request counts: {batch.request_counts}")
                return status
            elif status in ["canceled", "failed"]:
                print(f"Batch failed with status: {status}")
                return status
            elif elapsed_minutes > max_wait_minutes:
                print(f"Batch polling timeout after {max_wait_minutes} minutes")
                return "timeout"
            
            # Wait 30 seconds before next poll
            time.sleep(30)
            
        except Exception as e:
            print(f"Error polling batch status: {e}")
            time.sleep(30)


def process_batch_results(client: anthropic.Anthropic, batch_id: str, batch_requests: List[Dict]) -> Dict[str, str]:
    """
    Process batch results and extract translations
    
    Args:
        client: Anthropic client
        batch_id: Batch ID
        batch_requests: Original batch requests with metadata
        
    Returns:
        Dictionary mapping row indices to translations
    """
    try:
        # Get batch results
        results = client.messages.batches.results(batch_id)
        
        # Create mapping from custom_id to batch request info
        custom_id_to_info = {req["custom_id"]: req for req in batch_requests}
        
        translations = {}
        
        # Process each result
        for result in results:
            custom_id = result.custom_id
            
            if custom_id not in custom_id_to_info:
                continue
                
            batch_info = custom_id_to_info[custom_id]
            batch_indices = batch_info['_batch_indices']
            batch_sentences = batch_info['_batch_sentences']
            
            if result.result.type == "succeeded":
                # Parse the response
                response_text = result.result.message.content[0].text
                parsed_translations = parse_batch_response(response_text, len(batch_sentences))
                
                # Map translations to original row indices
                for idx, translation in zip(batch_indices, parsed_translations):
                    translations[idx] = translation
                    
            else:
                # Handle errors
                error_msg = f"ERROR: {result.result.type}"
                if hasattr(result.result, 'error'):
                    error_msg += f" - {result.result.error.message}"
                
                for idx in batch_indices:
                    translations[idx] = error_msg
        
        return translations
        
    except Exception as e:
        print(f"Error processing batch results: {e}")
        return {}


def parse_batch_response(response: str, expected_count: int) -> List[str]:
    """
    Parse the Claude API response to extract individual translations
    """
    try:
        lines = response.strip().split('\n')
        translations = []

        for line in lines:
            line = line.strip()
            if line and any(line.startswith(f"{i}.") for i in range(1, expected_count + 1)):
                translation = line.split('.', 1)[1].strip()
                translations.append(translation)

        while len(translations) < expected_count:
            translations.append("ERROR: Missing translation")

        return translations[:expected_count]

    except Exception as e:
        return ["ERROR: Parse failed"] * expected_count


def translate_dataset_batch(input_file: str, api_key: str, sentence_column: str = None,
                           output_file: str = None, batch_size: int = 20) -> pd.DataFrame:
    """
    Translate dataset using batch processing
    
    Args:
        input_file: Path to input CSV
        api_key: Anthropic API key
        sentence_column: Column with sentences
        output_file: Output file path
        batch_size: Sentences per batch request (max recommended: 50)
        
    Returns:
        DataFrame with translations
    """
    # Initialize client
    client = anthropic.Anthropic(api_key=api_key)
    
    # Load dataset
    df = pd.read_csv(input_file)
    df = df.drop(columns=["gloss"], errors="ignore")
    # Add ASL gloss column
    if 'asl_gloss' not in df.columns:
        df['asl_gloss'] = ''
    
    print(f"Preparing {len(df)} sentences for batch processing...")
    
    # Prepare batch requests
    batch_requests = prepare_batch_data(df, sentence_column, batch_size)
    
    print(f"Created {len(batch_requests)} batch requests")
    print(f"Batch size limit: {len(batch_requests) <= 100000} (max 100,000)")
    
    if len(batch_requests) > 100000:
        print("ERROR: Too many batch requests. Reduce batch size or split dataset.")
        return df
    
    # Create batch
    print("Creating message batch...")
    batch_id = create_message_batch(client, batch_requests)
    print(f"Batch created with ID: {batch_id}")
    
    # Poll for completion
    print("Polling for batch completion...")
    final_status = poll_batch_status(client, batch_id)
    
    if final_status != "ended":
        print(f"Batch processing failed with status: {final_status}")
        return df
    
    # Process results
    print("Processing batch results...")
    translations = process_batch_results(client, batch_id, batch_requests)
    
    # Apply translations to dataframe
    for idx, translation in translations.items():
        df.loc[idx, 'asl_gloss'] = translation
    
    # Save results
    if output_file:
        df.to_csv(output_file, index=False)
        print(f"Results saved to: {output_file}")
    
    # Summary
    successful = len([t for t in translations.values() if not t.startswith("ERROR")])
    print(f"Translation complete: {successful}/{len(df)} successful")
    
    return df


def estimate_batch_cost(input_file: str, sentence_column: str = None, batch_size: int = 20):
    """
    Estimate cost using batch pricing
    """
    df = pd.read_csv(input_file)
    df = df.drop(columns=["gloss"], errors="ignore")
    
    num_sentences = len(df)
    avg_length = df[sentence_column].fillna('').astype(str).str.len().mean()
    
    # Token estimation
    chars_per_token = 4.0
    input_tokens_per_sentence = avg_length / chars_per_token
    output_tokens_per_sentence = input_tokens_per_sentence * 0.75
    
    # Calculate batch overhead
    num_batches = (num_sentences + batch_size - 1) // batch_size
    prompt_tokens_per_batch = 800
    
    total_input_tokens = (input_tokens_per_sentence * num_sentences) + (prompt_tokens_per_batch * num_batches)
    total_output_tokens = output_tokens_per_sentence * num_sentences
    
    # BATCH PRICING - CORRECT VALUES
    batch_input_cost_per_million = 1.50   # $1.50 per 1M tokens
    batch_output_cost_per_million = 7.50  # $7.50 per 1M tokens
    
    input_cost = (total_input_tokens / 1_000_000) * batch_input_cost_per_million
    output_cost = (total_output_tokens / 1_000_000) * batch_output_cost_per_million
    estimated_cost = input_cost + output_cost
    
    # Compare to regular pricing
    regular_cost = estimated_cost * 2  # Regular pricing is 2x batch pricing
    savings = regular_cost - estimated_cost
    
    print(f"\nBATCH TRANSLATION COST ESTIMATION (Claude Sonnet 4)")
    print(f"=" * 60)
    print(f"Dataset: {input_file}")
    print(f"Sentences: {num_sentences:,}")
    print(f"Batch size: {batch_size} sentences per request")
    print(f"Number of batch requests: {num_batches:,}")
    print(f"Average sentence length: {avg_length:.1f} chars ({input_tokens_per_sentence:.1f} tokens)")
    print(f"")
    print(f"TOKEN BREAKDOWN:")
    print(f"  Total input tokens: {total_input_tokens:,.0f}")
    print(f"  Total output tokens: {total_output_tokens:,.0f}")
    print(f"")
    print(f"COST BREAKDOWN:")
    print(f"  Input cost: ${input_cost:.2f} (${batch_input_cost_per_million:.1f}/MTok)")
    print(f"  Output cost: ${output_cost:.2f} (${batch_output_cost_per_million:.1f}/MTok)")
    print(f"  Total batch cost: ${estimated_cost:.2f}")
    print(f"  Cost per sentence: ${estimated_cost/num_sentences:.4f}")
    print(f"")
    print(f"SAVINGS COMPARISON:")
    print(f"  Regular API cost: ${regular_cost:.2f}")
    print(f"  Batch API cost: ${estimated_cost:.2f}")
    print(f"  Savings: ${savings:.2f}")
    
    return estimated_cost, num_sentences


if __name__ == "__main__":
    INPUT_FILE = "ASLG_dataset_pre-processed_58k.csv"
    API_KEY = "your-anthropic-api-key"
    SENTENCE_COLUMN = "text"
    OUTPUT_FILE = "dataset_with_asl_translations_batch.csv"
    
    # Batch parameters (larger batches are more efficient)
    BATCH_SIZE = 25  # 25 sentences per batch request
    
    try:
        # Estimate cost with batch pricing
        estimated_cost, sentence_count = estimate_batch_cost(
            INPUT_FILE, SENTENCE_COLUMN, BATCH_SIZE
        )
        
        # Ask for confirmation
        proceed = input(f"\nProceed with BATCH translation of {sentence_count:,} sentences "
                       f"(estimated cost: ${estimated_cost:.2f})? (y/n): ")
        
        if proceed.lower() == 'y':
            print("\n" + "=" * 50)
            print("STARTING BATCH TRANSLATION")
            print("=" * 50)
            
            result_df = translate_dataset_batch(
                input_file=INPUT_FILE,
                api_key=API_KEY,
                sentence_column=SENTENCE_COLUMN,
                output_file=OUTPUT_FILE,
                batch_size=BATCH_SIZE
            )
            
            print(f"\nBatch translation complete! Check '{OUTPUT_FILE}' for results.")
        else:
            print("Translation cancelled.")
            
    except FileNotFoundError:
        print(f"Error: File '{INPUT_FILE}' not found.")
    except Exception as e:
        print(f"Error: {str(e)}")