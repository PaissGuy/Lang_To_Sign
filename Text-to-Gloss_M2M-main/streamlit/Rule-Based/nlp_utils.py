import re
import spacy
import subprocess
import sys
from typing import Optional
from constants import TIME_WORDS, LOC_PREPS, PRON_MAP, POSS_MAP, ARTICLES, BE_FORMS, NEG_WORDS

# Function to download spaCy model if not present
def ensure_spacy_model():
    try:
        nlp = spacy.load("en_core_web_sm")
        return nlp
    except OSError:
        print("🔄 spaCy English model not found. Downloading...")
        print("This may take a few minutes...")
        try:
            # Download the model
            subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
            print("✅ Model downloaded successfully!")
            # Load the model after download
            nlp = spacy.load("en_core_web_sm")
            return nlp
        except subprocess.CalledProcessError as e:
            print(f"❌ Error downloading spaCy model: {e}")
            print("Please install manually with: python -m spacy download en_core_web_sm")
            sys.exit(1)
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            sys.exit(1)

# Load spaCy model (download if necessary)
nlp = ensure_spacy_model()

def is_question(doc):
    text = doc.text.strip()
    return text.endswith("?")

def contains_wh(doc):
    wh_words = {"who", "what", "where", "when", "why", "how", "which"}
    wh_patterns = {
        "what": {"color", "time", "kind", "type", "size", "shape", "age", "about"},
        "which": {"one", "way", "direction"},
        "how": {"many", "much", "long", "often", "far", "old"}
    }
    
    found_words = []
    wh_indices = []  # Store indices of WH words to remove
    
    for i, token in enumerate(doc):
        if token.lower_ in wh_words:
            current_word = token.lower_
            wh_indices.append(i)  # Add the main WH word index
            
            # Check for multi-word patterns
            if current_word in wh_patterns:
                # Check next 1-2 tokens for pattern matches
                for j in range(1, 4):  # Look ahead 1, 2, or 3 tokens
                    if i + j < len(doc) and doc[i + j].lower_ in wh_patterns[current_word]:
                        compound_word = f"{current_word} {doc[i + j].lower_}"
                        found_words.append(compound_word)
                        wh_indices.append(i + j)  # Add the pattern word index
                        break
                else:
                    # If no compound pattern found, add just the single word
                    found_words.append(current_word)
            else:
                # For simple wh-words without patterns
                found_words.append(current_word)
    
    # Return both boolean, the found words, and indices to remove
    return len(found_words) > 0, found_words, wh_indices


def remove_wh_phrase(doc, wh_indices):
    """
    Remove WH phrases from the document text and create a new cleaned document.
    """
    if not wh_indices:
        return doc
    
    # Sort and remove duplicates
    wh_indices = sorted(set(wh_indices))
    
    # Create a list of tokens to keep
    tokens_to_keep = []
    for i, token in enumerate(doc):
        if i not in wh_indices:
            tokens_to_keep.append(token.text)
    
    # Reconstruct the text without WH phrases
    cleaned_text = " ".join(tokens_to_keep)
    
    # Clean up extra spaces and punctuation
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()
    cleaned_text = re.sub(r"\s+,", ",", cleaned_text)
    cleaned_text = re.sub(r"\s+\.", ".", cleaned_text)
    cleaned_text = re.sub(r"\s+\?", "?", cleaned_text)
    
    # Create a new spaCy document
    return nlp(cleaned_text)

def extract_time(doc) -> Optional[str]:
    # 1) phrase lookup
    s = doc.text.lower()
    for phrase, gloss in TIME_WORDS.items():
        if phrase in s:
            return gloss
    # 2) NER fallback
    for ent in doc.ents:
        if ent.label_ in {"DATE", "TIME"}:
            return ent.text.upper().replace(" ", "-")
    return None

def dobj_token(doc):
    for t in doc:
        if t.dep_ in {"dobj", "obj"}:
            return t
    return None

def nsubj_token(doc):
    for t in doc:
        if t.dep_ in {"nsubj", "nsubjpass"}:
            return t
    return None

def main_verb(doc):
    root = doc[:].root  
    if root.pos_ == "VERB":
        return root
    for t in doc:
        if t.pos_ == "VERB" and t.head == root:
            return t
    return None

def find_indirect_object(doc):
    """Find indirect object in various syntactic patterns"""
    # Look for dative case
    for token in doc:
        if token.dep_ in {"dative", "iobj"}:
            return token
    
    # Look for prepositional indirect object (to + NP)
    for token in doc:
        if token.dep_ == "prep" and token.lower_ == "to":
            pobj = next((c for c in token.children if c.dep_ == "pobj"), None)
            if pobj:
                return pobj
    
    # Look for benefactive (for + NP)
    for token in doc:
        if token.dep_ == "prep" and token.lower_ == "for":
            pobj = next((c for c in token.children if c.dep_ == "pobj"), None)
            if pobj:
                return pobj
    
    return None

def clean_tokens(text: str) -> str:
    # Remove existential "there is/there are" 
    text = re.sub(r"\bthere\s+(is|are|was|were)\s+", "", text, flags=re.I)
    # Remove BE verbs from present continuous questions (am/is/are + pronoun + verbING)
    text = re.sub(r"\b(am|is|are)\s+(\w+)\s+(\w+)ing\b", r"\2 \3", text, flags=re.I)  # Removed "ing"
    # Remove BE verbs from past continuous questions (was/were + pronoun + verbING)  
    text = re.sub(r"\b(was|were)\s+(\w+)\s+(\w+)ing\b", r"\2 \3", text, flags=re.I)  # Removed "ing"
    # Only remove articles - keep BE verbs for other structures
    text = re.sub(r"\b(" + "|".join(ARTICLES) + r")\b", "", text, flags=re.I)
    # Clean up extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    
    return text
