import streamlit as st
import json
import os
import re
import nltk
from collections import defaultdict
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# --- 0. App Setup & Prerequisities ---
# Ensure you have the required libraries installed:
# pip install streamlit nltk wordcloud matplotlib

# --- 1. Advanced Data Loading and Structuring ---

@st.cache_data
def load_bhojpuri_data(filepath="bhojpuri.json"):
    """
    Loads the Bhojpuri word data from the JSON file.
    Handles file not found and JSON decoding errors gracefully.
    """
    if not os.path.exists(filepath):
        st.error(f"Fatal Error: The data file '{filepath}' was not found.")
        st.error("Please ensure `bhojpuri.json` is in the same directory as this script.")
        return None
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except json.JSONDecodeError:
        st.error(f"Fatal Error: Could not decode the JSON from '{filepath}'. Please check its format.")
        return None
    return None

@st.cache_data
def create_intelligent_correction_map(data):
    """
    Creates a highly detailed mapping from Roman variations to the full word object.
    This map is the core of our intelligent correction logic.
    """
    if not data or 'words' not in data:
        return {}, {}
    
    correction_map = {}
    standard_word_map = {}
    
    for word_entry in data['words']:
        word_entry['frequency'] = int(word_entry.get('frequency', 0))
        if "roman_standard" in word_entry:
            standard_word = word_entry["roman_standard"].lower()
            correction_map[standard_word] = word_entry
            standard_word_map[standard_word] = word_entry
        if "roman_typos" in word_entry:
            for typo in word_entry["roman_typos"]:
                correction_map[typo.lower()] = word_entry
                
    return correction_map, standard_word_map

# --- 2. NLP-Powered Correction Logic ---

def get_levenshtein_distance(s1, s2):
    """Calculates the Levenshtein distance between two strings."""
    if len(s1) < len(s2):
        return get_levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def find_best_suggestion(word, standard_word_map, max_distance=2):
    """Finds the best suggestion for an unknown word using a hybrid approach."""
    word_lower = word.lower()
    candidates = []
    for standard_word, word_info in standard_word_map.items():
        distance = get_levenshtein_distance(word_lower, standard_word)
        if distance <= max_distance:
            candidates.append((distance, -word_info['frequency'], word_info['roman_standard'], word_info))
    
    if not candidates:
        return None

    candidates.sort()
    return candidates[0][3]

def preprocess_and_autocorrect(text, correction_map, standard_word_map):
    """Processes the input text using NLP tokenization and applies the correction logic."""
    tokens = nltk.word_tokenize(text)
    results = []
    for token in tokens:
        if not re.match(r'^[a-zA-Z]+$', token):
            results.append({'original': token, 'status': 'punctuation/number', 'corrected_roman': token, 'corrected_devanagari': token})
            continue

        token_lower = token.lower()
        result_entry = {'original': token}
        if token_lower in correction_map:
            word_info = correction_map[token_lower]
            result_entry.update({
                'corrected_roman': word_info['roman_standard'],
                'corrected_devanagari': word_info['devanagari'],
                'info': word_info,
                'status': 'correct' if token_lower == word_info['roman_standard'].lower() else 'typo_corrected'
            })
        else:
            suggestion_info = find_best_suggestion(token, standard_word_map)
            if suggestion_info:
                result_entry.update({
                    'corrected_roman': suggestion_info['roman_standard'],
                    'corrected_devanagari': suggestion_info['devanagari'],
                    'info': suggestion_info,
                    'status': 'suggestion'
                })
            else:
                result_entry.update({
                    'corrected_roman': token,
                    'corrected_devanagari': token,
                    'status': 'unknown'
                })
        results.append(result_entry)
    return results

# --- 3. UI and Visualization Components ---

def apply_custom_styling():
    """Injects custom CSS for a professional look and feel."""
    st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');
            
            html, body, [class*="st-"] {
                font-family: 'Poppins', sans-serif;
            }
            
            .st-emotion-cache-1y4p8pa {
                padding-top: 2rem;
            }

            .st-emotion-cache-1v0mbdj > img {
                border-radius: 0.5rem;
            }

            .st-emotion-cache-16txtl3 {
                padding: 1rem 1.5rem;
            }

            h1 {
                font-weight: 600;
                color: #1a1a2e;
            }
            
            h2, h3 {
                font-weight: 600;
                color: #16213e;
            }

            /* Main output boxes */
            .output-box {
                background-color: #ffffff;
                border: 1px solid #e0e0e0;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 4px 12px rgba(0,0,0,0.05);
                margin-bottom: 1rem;
            }
            .output-box-devanagari {
                font-size: 26px;
                color: #0f3460;
            }
            .output-box-roman {
                font-family: monospace;
                font-size: 24px;
                color: #537895;
            }
            
            /* Analysis cards */
            .analysis-card {
                padding: 15px;
                border-radius: 8px;
                background-color: #f8f9fa;
                margin-bottom: 12px;
                border: 1px solid #e9ecef;
                transition: all 0.2s ease-in-out;
            }
            .analysis-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 16px rgba(0,0,0,0.07);
            }
            .analysis-card p {
                margin: 0;
            }
            .analysis-card hr {
                margin: 8px 0;
                border-top: 1px solid #dee2e6;
            }
            .tag {
                display: inline-block;
                background-color:#e9ecef;
                color:#495057;
                padding: 3px 9px;
                border-radius:15px;
                font-size:12px;
                margin-right: 5px;
                margin-top: 5px;
            }
        </style>
    """, unsafe_allow_html=True)

def render_analysis_output(results):
    """Renders the corrected output with the new styling."""
    full_devanagari = ""
    full_roman = ""
    for i, res in enumerate(results):
        full_devanagari += res['corrected_devanagari']
        full_roman += res['corrected_roman']
        if (i + 1 < len(results)) and (results[i+1]['status'] not in ['punctuation/number']):
             full_devanagari += " "
             full_roman += " "

    st.markdown(f"<div class='output-box output-box-devanagari'>{full_devanagari}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='output-box output-box-roman'>{full_roman}</div>", unsafe_allow_html=True)
    
    st.subheader("Word-by-Word Analysis")
    status_colors = {
        'correct': '#28a745', 'typo_corrected': '#fd7e14', 'suggestion': '#17a2b8',
        'unknown': '#dc3545', 'punctuation/number': '#6c757d'
    }

    for res in results:
        if res['status'] == 'punctuation/number': continue

        color = status_colors[res['status']]
        status_text = res['status'].replace('_', ' ').title()
        
        card_html = f"""
        <div class="analysis-card" style="border-left: 5px solid {color};">
            <p><b style = "color : black;">Original:</b> <code>{res['original']}</code> &nbsp; <span style="color: {color}; font-weight: 600;">{status_text}</span></p>
            <hr>
            <p style = "color : green;"><b style = "color : black;">Correction:</b> {res['corrected_devanagari']} ({res['corrected_roman']})</p>
        """
        if 'info' in res:
            info = res['info']
            card_html += f"""<div>
                <span class="tag">{info.get('category', 'N/A').title()}</span>
                <span class="tag">Gender: {info.get('gender', 'N/A').title()}</span>
                <span class="tag">Frequency: {info.get('frequency', 'N/A')}</span>
            </div>"""
        card_html += "</div>"
        st.markdown(card_html, unsafe_allow_html=True)

def generate_word_cloud(standard_word_map):
    """Creates and displays a word cloud from the dictionary frequencies."""
    st.header("Bhojpuri Word Frequency Map")
    st.markdown("This visualization shows the most common words in our Bhojpuri dictionary. The larger the word, the higher its frequency.")
    
    # Create a frequency dictionary for the word cloud
    frequencies = {info['roman_standard']: info['frequency'] for info in standard_word_map.values() if info['frequency'] > 0}

    if not frequencies:
        st.warning("No word frequencies found in the data to generate a map.")
        return

    with st.spinner("Generating your cool word map..."):
        try:
            wordcloud = WordCloud(
                width=800,
                height=500,
                background_color='white',
                colormap='viridis',
                contour_color='steelblue',
                contour_width=1,
                random_state=42
            ).generate_from_frequencies(frequencies)

            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Could not generate the word cloud. Error: {e}")

# --- 4. Main Application ---
def main():
    st.set_page_config(page_title="Bhojpuri Linguistic Suite", layout="wide", initial_sidebar_state="auto")
    apply_custom_styling()

    # --- NLTK Download Check ---
    try:
        nltk.data.find('tokenizers/punkt')
    except nltk.downloader.DownloadError:
        with st.spinner("First-time setup: Downloading the 'punkt' tokenizer..."):
            nltk.download('punkt')
        st.success("Download complete! Please refresh the page.")
        st.stop()

    # --- Data Loading ---
    bhojpuri_data = load_bhojpuri_data()
    if bhojpuri_data is None:
        st.stop()
    correction_map, standard_word_map = create_intelligent_correction_map(bhojpuri_data)

    # --- App Header ---
    st.title("🦚 Bhojpuri Linguistic Suite")
    st.markdown("An advanced tool to correct, analyze, and visualize the Bhojpuri language.")

    # --- App Tabs ---
    tab1, tab2 = st.tabs(["✍️ Corrector Tool", "🗺️ Word Map"])

    with tab1:
        st.header("Romanized Bhojpuri Corrector")
        user_input = st.text_area(
            "Enter your text",
            height=150,
            placeholder="Jaise: Hum ghr jaat bani... (जैसे: हम घर जात बानी...)",
            label_visibility="collapsed"
        )
        if user_input:
            with st.spinner("Analyzing and correcting your text..."):
                results = preprocess_and_autocorrect(user_input, correction_map, standard_word_map)
                st.subheader("Correction Results")
                render_analysis_output(results)

    with tab2:
        generate_word_cloud(standard_word_map)

    # --- Footer ---
    st.markdown("---")
    with st.expander("View the raw dictionary data (from bhojpuri.json)"):
        st.json(bhojpuri_data)

if __name__ == "__main__":
    main()