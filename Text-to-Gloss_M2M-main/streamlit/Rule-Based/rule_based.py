import streamlit as st
import re

from nlp_utils import nlp, clean_tokens, extract_time, contains_wh, is_question,remove_wh_phrase
from gloss_utils import build_comment
from topic_utils import choose_topics

from GlossToVideo import VideoLookup
import base64


# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


def video_to_base64(video_file_path):
    with open(video_file_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode("utf-8")


@st.cache_resource(show_spinner="Loading Gloss To Video files…")
def get_video_lookup_instance():
    return VideoLookup()

lookup_ins = get_video_lookup_instance()


def english_to_asl_gloss(sentence: str) -> str:
    s = clean_tokens(sentence)
    doc = nlp(s)
    time_gloss = extract_time(doc)
    wh_flag, wh_phrase, wh_indices = contains_wh(doc)
    q_flag = is_question(doc)

      # Create document with WH phrases removed
    doc_removed_wh_phrase = remove_wh_phrase(doc, wh_indices)

    topics, topic_heads, _why = choose_topics(doc_removed_wh_phrase,wh_flag,q_flag)
    comment = build_comment(doc_removed_wh_phrase, topic_heads,wh_flag,q_flag,wh_phrase)

    if time_gloss and topics:
        # Get the first (main) topic and compare it to the time gloss
        main_topic = topics[0].upper()
        if main_topic == time_gloss:
            time_gloss = None  # Suppress the separate time gloss

    # Build TTC
    chunks = []
    if time_gloss:
        chunks.append(time_gloss)

    if topics:
        topic_str = " ".join(t.upper() for t in topics)
        # Remove all topic markers, just add the topic string
        if comment:
            chunks.append(f"{topic_str}")  # No _t, just the topic
        else:
            chunks.append(topic_str)

    if comment:
        chunks.append(comment.upper())

    gloss = " ".join(chunks).strip()
    # Add question markers
    if wh_flag:
        gloss = gloss + "?"
    elif q_flag:
        gloss = gloss + "?"
    # final cleanup
    gloss = re.sub(r"\s+,", ",", gloss)
    gloss = re.sub(r"\s+", " ", gloss).strip()
    return gloss



# Streamlit app layout
st.set_page_config(page_title="ASL Translator", page_icon="🤟", layout="wide")

# Sidebar with information
with st.sidebar:
    #st.title("🤟 ASL Translator")
    
    
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Main chat interface#
# st.title("🤟 ASL Translator")
st.markdown("Enter English sentences to get ASL gloss translations!")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Enter an English sentence"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate ASL translation
    with st.chat_message("assistant"):
        with st.spinner("Translating..."):
            try:
                asl_translation = english_to_asl_gloss(prompt)
                st.markdown(f"**ASL Gloss:** {asl_translation}")


                ############### Gloss to Video
                gloss_list = asl_translation.split(" ")
                print(asl_translation)
                
                with st.spinner("Generating video..."):
                    video_path = lookup_ins.run_local_lookup(gloss_list)
                    video_b64 = video_to_base64(video_path)

                    # video_url = pathlib.Path(video_path).absolute().as_uri()
                if video_path:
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
                    # st.video(video_path)
                else:
                    st.warning("No matching videos found for this gloss.")
                
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": f"**ASL Gloss:** {asl_translation}"})
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})