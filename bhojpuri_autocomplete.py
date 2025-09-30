# --- 0. Setup and Imports ---
import re
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Embedding, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from collections import defaultdict

# --- 1. Data Preparation and Preprocessing ---

def load_and_clean_data(filepath, num_samples=None):
    """Loads and cleans the Bhojpuri corpus from a text file."""
    print(f"Loading data from {filepath}...")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            # We add a period to each line to help the model learn sentence endings.
            lines = [line.strip() + ' .' for line in f.read().strip().split('\n')]
    except FileNotFoundError:
        print(f"Error: Corpus file not found at {filepath}")
        return []

    if num_samples:
        lines = lines[:min(num_samples, len(lines))]

    # Basic cleaning: Keep only Devanagari characters, spaces, and the period.
    cleaned_lines = []
    for line in lines:
        line = re.sub(r'[^\u0900-\u097F\s.]', '', line)
        cleaned_lines.append(line.strip())
    
    print(f"Loaded and cleaned {len(cleaned_lines)} sentences.")
    return cleaned_lines

# --- 2. Feature Engineering for the Model ---

def create_training_sequences(lines, tokenizer):
    """Converts sentences into sequences of n-grams for training."""
    input_sequences = []
    vocab_size = len(tokenizer.word_index) + 1

    for line in lines:
        token_list = tokenizer.texts_to_sequences([line])[0]
        for i in range(1, len(token_list)):
            n_gram_sequence = token_list[:i+1]
            input_sequences.append(n_gram_sequence)

    max_sequence_len = max([len(x) for x in input_sequences])
    input_sequences = np.array(pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre'))

    # Predictors are all words except the last; label is the last word
    predictors, label = input_sequences[:,:-1], input_sequences[:,-1]
    label = to_categorical(label, num_classes=vocab_size)
    
    print(f"Created {len(predictors)} training sequences.")
    return predictors, label, max_sequence_len, vocab_size

# --- 3. Model Definition ---

def build_autocomplete_model(max_sequence_len, vocab_size, latent_dim=256):
    """Builds a complex, stacked LSTM model for next-word prediction."""
    print("Building the neural network model...")
    
    inputs = Input(shape=(max_sequence_len - 1,))
    # Embedding layer converts word indices into dense vectors of fixed size.
    embedding = Embedding(vocab_size, latent_dim, input_length=max_sequence_len - 1)(inputs)
    # Dropout helps prevent overfitting.
    x = Dropout(0.2)(embedding)
    
    # First LSTM layer. return_sequences=True is crucial for stacking.
    x = LSTM(latent_dim, return_sequences=True)(x)
    x = Dropout(0.2)(x)
    
    # Second LSTM layer.
    x = LSTM(latent_dim)(x)
    
    # The final layer predicts the next word. Softmax makes the output a probability distribution.
    outputs = Dense(vocab_size, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()
    return model

# --- 4. Exporting Suggestions for the Web App ---

def export_suggestions_json(lines, filename='suggestions.json', n=3):
    """
    Creates a simple N-gram statistical model and exports it as a JSON file.
    This is a lightweight way to provide fast suggestions in the frontend,
    separate from the powerful but heavy deep learning model.
    """
    print(f"Building a statistical {n}-gram model for the web app...")
    model = defaultdict(lambda: defaultdict(int))
    
    for line in lines:
        words = line.split()
        # Create n-grams from the words
        for i in range(len(words) - n + 1):
            key = tuple(words[i:i+n-1])
            value = words[i+n-1]
            model[key][value] += 1
            
    # Convert the statistical model into a JSON-friendly format
    output_model = {}
    for key, next_words in model.items():
        # Join the words in the key to form a string
        context = " ".join(key)
        # Sort the possible next words by frequency and take the top 5
        sorted_suggestions = sorted(next_words.items(), key=lambda item: item[1], reverse=True)
        output_model[context] = [word for word, count in sorted_suggestions[:5]]

    print(f"Exporting {len(output_model)} suggestion contexts to {filename}...")
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(output_model, f, ensure_ascii=False, indent=2)

# --- 5. Main Execution ---

if __name__ == "__main__":
    CORPUS_FILE = 'bhojpuri_corpus.txt'
    
    # --- IMPORTANT ---
    # Create the 'bhojpuri_corpus.txt' file and populate it with your 88,322 sentences.
    # For demonstration, we create a small dummy file if it doesn't exist.
    if not os.path.exists(CORPUS_FILE):
        print(f"'{CORPUS_FILE}' not found. Creating a small dummy file for demonstration.")
        print("WARNING: The model will perform poorly with this tiny dataset.")
        dummy_data = [
            "रउआ कइसे बानी", "हम ठीक बानी", "तोहार नाँव का ह",
            "आज मौसम बहुते सुहावन बा", "काल्ह हम पटना जाइब", "भोजपुरी हमार मातृभाषा ह",
            "भारत एगो महान देश ह", "हमरा एगो गिलास पानी चाहीं",
            "ई फल बहुते मीठ बा", "उ आपन काम करत बा"
        ]
        with open(CORPUS_FILE, 'w', encoding='utf-8') as f:
            f.write('\n'.join(dummy_data * 50)) # Make it a bit larger for demo

    # Load and preprocess the entire dataset
    # For a real run with 88k sentences, you might set num_samples=None
    all_lines = load_and_clean_data(CORPUS_FILE, num_samples=10000) 

    if all_lines:
        # --- Task 1: Export the lightweight suggestion model for the web app ---
        # We use trigrams (n=3) for context of two words predicting the third.
        export_suggestions_json(all_lines, filename='suggestions.json', n=3)

        # --- Task 2: Train the complex Deep Learning model ---
        tokenizer = Tokenizer(oov_token='<unk>')
        tokenizer.fit_on_texts(all_lines)

        X, y, max_len, vocab_size = create_training_sequences(all_lines, tokenizer)
        
        model = build_autocomplete_model(max_len, vocab_size)
        
        print("\nStarting deep learning model training...")
        # NOTE: Training on 88k sentences will take a very long time and requires a GPU.
        # For this demonstration, we'll run for only a few epochs.
        model.fit(X, y, epochs=20, batch_size=128, verbose=1)
        
        print("\nSaving trained model...")
        model.save('bhojpuri_autocomplete_dl_model.h5')
        
        # Save the tokenizer as well
        tokenizer_json = tokenizer.to_json()
        with open('tokenizer.json', 'w', encoding='utf-8') as f:
            f.write(json.dumps(tokenizer_json, ensure_ascii=False))

        print("\n--- Training and Export Process Complete! ---")
        print("You can now open 'autocomplete_app.html' in your browser.")
