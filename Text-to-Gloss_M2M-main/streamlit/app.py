import streamlit as st
import subprocess
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))

# Configure the page
st.set_page_config(
    page_title="ASL Translator",
    page_icon="ICON/ASL.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar navigation
col1, col2, col3 = st.sidebar.columns([1, 2, 1])
with col2:
    if os.path.exists("ICON/ASL.ico"):
        st.image("ICON/ASL.ico", width=50)
    else:
        st.markdown("## 🤟")  

st.sidebar.title("Text to ASL Gloss")

# Approach selection
approach = st.sidebar.radio(
    "Select a translation approach:",
    ["Rule-Based", "Deep Learning Model", "Claude LLM API"],
    index=0
)

# Footer
st.sidebar.markdown("---")

# Main content area
st.title("🤟 ASL Translator")
st.markdown("""
Welcome to the ASL Translator app! This tool helps convert English sentences to American Sign Language (ASL) gloss notation.

Select an approach from the sidebar to get started.
""")
st.markdown("---")

# Run the selected approach
if approach == "Rule-Based":
    try:
        rule_based_path = os.path.join(current_dir, "Rule-Based","rule_based.py")
        rule_based_dir = os.path.join(current_dir, "Rule-Based")
        if rule_based_dir not in sys.path:
               sys.path.append(rule_based_dir)
        
        with open(rule_based_path, 'r', encoding='utf-8') as file:
            code = file.read()
            exec(code)
    except UnicodeDecodeError:
        # Fallback for encoding issues
        try:
            with open(rule_based_path, 'r', encoding='latin-1') as file:
                code = file.read()
                exec(code)
        except Exception as e:
            st.error(f"Error running Rule-Based approach: {str(e)}")
    except Exception as e:
        st.error(f"Error running Rule-Based approach: {str(e)}")
        st.info("Make sure rule_based.py exists in the proper directory.")

elif approach == "Deep Learning Model":
    try:
        # Get the directory of the current file
        dl_path = os.path.join(current_dir, "DeepLearning","English2Gloss.py")
        dl_dir = os.path.join(current_dir, "DeepLearning")
        if dl_dir not in sys.path:
                sys.path.append(dl_dir)
        
        with open(dl_path, 'r', encoding='utf-8') as file:
            code = file.read()
            exec(code)
    except UnicodeDecodeError:
        # Fallback for encoding issues
        try:
            with open(dl_path, 'r', encoding='latin-1') as file:
                code = file.read()
                exec(code)
        except Exception as e:
            st.error(f"Error running Deep Learning approach: {str(e)}")
    except Exception as e:
        st.error(f"Error running Deep Learning approach: {str(e)}")
        st.info("Make sure English2Gloss.py exists in the proper directory.")

elif approach == "Claude LLM API":
    try:
        # Get the directory of the current file
        llm_path = os.path.join(current_dir,"LLM", "llm_api.py")
        llm_dir = os.path.join(current_dir, "LLM")
        if llm_dir not in sys.path:
            sys.path.append(llm_dir)
        
        with open(llm_path, 'r', encoding='utf-8') as file:
            code = file.read()
            exec(code)
    except UnicodeDecodeError:
        # Fallback for encoding issues
        try:
            with open(llm_path, 'r', encoding='latin-1') as file:
                code = file.read()
                exec(code)
        except Exception as e:
            st.error(f"Error running LLM API approach: {str(e)}")
    except Exception as e:
        st.error(f"Error running LLM API approach: {str(e)}")
        st.info("Make sure llm_api.py exists in the proper directory.")