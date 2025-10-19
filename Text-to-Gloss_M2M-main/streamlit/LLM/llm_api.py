import streamlit as st
from typing import List
import anthropic

# --- Translation function ---

def translate_to_asl_gloss(sentence: str, api_key: str, model: str = "claude-sonnet-4-20250514") -> str:
    """Translate a single English sentence to ASL gloss using Claude API"""
    try:
        client = anthropic.Anthropic(api_key=api_key)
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
            max_tokens=1000,  
            temperature=0.1,
            messages=[{"role": "user", "content": prompt}]
        )

        response_text = message.content[0].text.strip()
        return response_text

    except Exception as e:
        return f"ERROR: Translation failed ({e})"

# --- Streamlit UI ---

st.subheader("English → ASL Gloss Chatbot")

# Sidebar for API and model
st.sidebar.header("API & Model Settings")
api_key = st.sidebar.text_input("Anthropic API Key:", type="password")
model = st.sidebar.selectbox("Claude Model:", ["claude-sonnet-4-20250514", "claude-instant-1"])

# Chat-like interface
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

sentence_input = st.text_input("Type your English sentence here:")

if st.button("Send"):
    if not api_key:
        st.warning("Please enter your API key!")
    elif not sentence_input.strip():
        st.warning("Please enter a sentence.")
    else:
        with st.spinner("Translating…"):
            translation = translate_to_asl_gloss(sentence_input.strip(), api_key, model)
        # Save to chat history
        st.session_state.chat_history.append({"english": sentence_input.strip(), "asl": translation})
        sentence_input = ""  # clear input

# Display chat history
for entry in st.session_state.chat_history:
    st.markdown(f"**English:** {entry['english']}")
    st.success(f"ASL Gloss: {entry['asl']}")
