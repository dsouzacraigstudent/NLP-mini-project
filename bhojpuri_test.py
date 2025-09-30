import json
import os
import re
from collections import Counter, defaultdict
import math
import streamlit as st

# TrieNode for the autocomplete word completion model
class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end_of_word = False
        self.frequency = 0

class BhojpuriLanguageModel:
    """
    A comprehensive model for Bhojpuri autocorrection and autocomplete.
    It combines a word lexicon, an N-gram context model, and a Trie for prefix matching.
    """
    def __init__(self, json_path="bhojpuri.json", corpus_path="bhojpuri_corpus.txt"):
        # This class remains the same as before, containing the core logic.
        self.unigram_counts = Counter()
        self.bigram_counts = defaultdict(Counter)
        self.trigram_counts = defaultdict(lambda: defaultdict(Counter))
        self.correction_map = {}
        self.lexicon = set()
        self.trie_root = TrieNode()

        self._train_from_json(json_path)
        self._train_from_corpus(corpus_path)
        self._build_trie()

    def _train_from_json(self, json_path):
        """Loads the lexicon and known typos from the JSON file."""
        if not os.path.exists(json_path):
            st.warning(f"JSON file '{json_path}' not found. Model will be limited.")
            return
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for entry in data['words']:
            word = entry['devanagari']
            freq = int(entry.get('frequency', 1))
            self.lexicon.add(word)
            self.unigram_counts[word] += freq
            self.correction_map[word] = word
            for typo in entry.get('devanagari_typos', []):
                self.correction_map[typo] = word

    def _train_from_corpus(self, corpus_path):
        """Trains the N-gram models from the text corpus."""
        if not os.path.exists(corpus_path):
            st.warning(f"Corpus file '{corpus_path}' not found. Contextual features will be weak.")
            return
        
        with open(corpus_path, 'r', encoding='utf-8') as f:
            for line in f:
                tokens = ['<s>', '<s>'] + re.findall(r'[\u0900-\u097F]+', line.strip()) + ['</s>']
                for token in tokens[2:-1]:
                    if token not in self.lexicon:
                        self.lexicon.add(token)
                    self.unigram_counts[token] += 1
                for i in range(len(tokens) - 2):
                    t1, t2, t3 = tokens[i], tokens[i+1], tokens[i+2]
                    self.bigram_counts[t2][t3] += 1
                    self.trigram_counts[t1][t2][t3] += 1

    def _build_trie(self):
        """Builds the Trie for fast prefix-based autocomplete."""
        for word, freq in self.unigram_counts.items():
            node = self.trie_root
            for char in word:
                if char not in node.children:
                    node.children[char] = TrieNode()
                node = node.children[char]
            node.is_end_of_word = True
            node.frequency = freq

    def _damerau_levenshtein_distance(self, s1, s2):
        d = {}
        lenstr1, lenstr2 = len(s1), len(s2)
        for i in range(-1, lenstr1 + 1): d[(i, -1)] = i + 1
        for j in range(-1, lenstr2 + 1): d[(-1, j)] = j + 1
        for i in range(lenstr1):
            for j in range(lenstr2):
                cost = 0 if s1[i] == s2[j] else 1
                d[(i, j)] = min(d[(i - 1, j)] + 1, d[(i, j - 1)] + 1, d[(i - 1, j - 1)] + cost)
                if i > 0 and j > 0 and s1[i] == s2[j - 1] and s1[i - 1] == s2[j]:
                    d[(i, j)] = min(d[(i, j)], d.get((i - 2, j - 2), float('inf')) + cost)
        return d[lenstr1 - 1, lenstr2 - 1]

    def _get_candidates(self, word, max_distance=2):
        return [w for w in self.lexicon if self._damerau_levenshtein_distance(word, w) <= max_distance]

    def correct_sentence(self, sentence):
        tokens = ['<s>', '<s>'] + re.findall(r'[\u0900-\u097F]+|\S', sentence)
        corrected_tokens = []
        for i in range(2, len(tokens)):
            token = tokens[i]
            if token in self.lexicon or not re.match(r'[\u0900-\u097F]+', token):
                corrected_tokens.append(token)
                tokens[i] = token # Ensure the original token list is also updated for context
                continue

            prev2, prev1 = tokens[i-2], tokens[i-1]
            candidates = self._get_candidates(token)
            if not candidates:
                corrected_tokens.append(token)
                continue

            best_candidate = token
            max_score = -float('inf')
            for cand in candidates:
                dist = self._damerau_levenshtein_distance(token, cand)
                error_prob = 1 / (1 + dist**2)
                total_words = sum(self.unigram_counts.values())
                log_unigram_prob = math.log(self.unigram_counts.get(cand, 1) / total_words)
                
                trigram_count = self.trigram_counts[prev2][prev1].get(cand, 0)
                bigram_context_count = sum(self.trigram_counts[prev2][prev1].values())
                log_trigram_prob = math.log((trigram_count + 1) / (bigram_context_count + len(self.lexicon)))
                
                bigram_count = self.bigram_counts[prev1].get(cand, 0)
                unigram_context_count = self.unigram_counts.get(prev1, 1)
                log_bigram_prob = math.log((bigram_count + 1) / (unigram_context_count + len(self.lexicon)))
                
                log_lang_model_prob = 0.6 * log_trigram_prob + 0.3 * log_bigram_prob + 0.1 * log_unigram_prob
                score = 0.7 * log_lang_model_prob + 0.3 * math.log(error_prob)

                if score > max_score:
                    max_score = score
                    best_candidate = cand
            
            corrected_tokens.append(best_candidate)
            tokens[i] = best_candidate # Update token list for future context
        
        result = " ".join(corrected_tokens)
        return re.sub(r'\s+([।?!,.;:])', r'\1', result)

    def get_autocomplete_suggestions(self, prefix, limit=5):
        node = self.trie_root
        for char in prefix:
            if char not in node.children: return []
            node = node.children[char]
        suggestions = []
        def _find_words(n, current_prefix):
            if n.is_end_of_word: suggestions.append((current_prefix, n.frequency))
            for char, child_node in n.children.items(): _find_words(child_node, current_prefix + char)
        _find_words(node, prefix)
        suggestions.sort(key=lambda x: x[1], reverse=True)
        return [word for word, freq in suggestions[:limit]]

    def get_next_word_predictions(self, text, limit=5):
        tokens = ['<s>'] + re.findall(r'[\u0900-\u097F]+', text.strip())
        prev2, prev1 = tokens[-2], tokens[-1]
        if prev2 in self.trigram_counts and prev1 in self.trigram_counts[prev2]:
            candidates = self.trigram_counts[prev2][prev1].items()
        elif prev1 in self.bigram_counts:
            candidates = self.bigram_counts[prev1].items()
        else:
            candidates = self.unigram_counts.items()
        sorted_candidates = sorted(candidates, key=lambda item: item[1], reverse=True)
        return [word for word, freq in sorted_candidates[:limit]]

# --- Streamlit UI Application ---

@st.cache_resource
def load_model():
    """Load and cache the language model to avoid reloading on every interaction."""
    with st.spinner("Loading Bhojpuri Language Model... This may take a moment."):
        model = BhojpuriLanguageModel(json_path="bhojpuri.json", corpus_path="bhojpuri_corpus.txt")
    return model

def main():
    st.set_page_config(page_title="Bhojpuri AI Assistant", layout="wide")
    
    st.title("🇮🇳 Bhojpuri AI Language Assistant")
    st.markdown("An interactive tool for autocorrection and autocomplete, powered by a probabilistic language model.")

    model = load_model()

    tab1, tab2 = st.tabs(["✍️ Autocorrector", "🔍 Autocomplete"])

    # --- Autocorrector Tab ---
    with tab1:
        st.header("Sentence-Level Correction")
        st.write("Type a sentence in Devanagari or choose an example below. The model will correct spelling and common grammatical errors based on context.")
        
        example_sentences = {
            "Example 1: Simple Typo": "हम घर जात पनी।",
            "Example 2: Contextual Error": "तू कैसन बाड़।",
            "Example 3: Multiple Spelling Errors": "आज मौसिम बहोत अच्छा बा",
            "Example 4: Complex Sentence": "भारत के जमीनी सीमा जेवन देशन की संघे साझा बा",
            "Custom Input": ""
        }

        option = st.selectbox("Choose an example or select 'Custom Input':", list(example_sentences.keys()), key="example_selector")

        # Use session state to manage the text area content based on selection
        if 'current_option' not in st.session_state or st.session_state.current_option != option:
            st.session_state.current_option = option
            st.session_state.text_area = example_sentences[option]

        input_sentence = st.text_area("Enter your sentence here:", st.session_state.text_area, height=100, key="corrector_input")
        
        if st.button("Correct Sentence", type="primary"):
            if input_sentence:
                with st.spinner("Analyzing and correcting..."):
                    corrected_sentence = model.correct_sentence(input_sentence)
                    st.subheader("Results")
                    st.markdown(f"**Original:**\n> {input_sentence}")
                    st.markdown(f"**Corrected:**\n> <p style='font-size: 1.2em; color: green;'>{corrected_sentence}</p>", unsafe_allow_html=True)
            else:
                st.warning("Please enter a sentence to correct.")

    # --- Autocomplete Tab ---
    with tab2:
        st.header("Autocomplete and Prediction")
        
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Word Completion")
            st.write("As you type a word, this tool will suggest the most likely completions.")
            prefix_input = st.text_input("Start typing a word:", "कइस")
            if prefix_input:
                suggestions = model.get_autocomplete_suggestions(prefix_input)
                if suggestions:
                    st.write("Suggestions:")
                    for s in suggestions:
                        st.markdown(f"- `{s}`")
                else:
                    st.info("No suggestions found for this prefix.")

        with col2:
            st.subheader("Next-Word Prediction")
            st.write("Enter one or more words to see the most likely words to follow.")
            context_input = st.text_input("Enter a context:", "हम घर")
            if context_input:
                predictions = model.get_next_word_predictions(context_input)
                if predictions:
                    st.write("Predictions:")
                    for p in predictions:
                        st.markdown(f"- `{p}`")
                else:
                    st.info("Could not predict next word.")

if __name__ == "__main__":
    # The main entry point is now the Streamlit app
    main()

