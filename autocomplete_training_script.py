# --- 0. Setup and Imports ---
import re
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, LSTM, Dense, Embedding, Dropout, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import Sequence
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from collections import defaultdict
import math

# --- CONFIGURATION ---
# Centralized configuration for easy tuning of hyperparameters.
CONFIG = {
    "num_samples": None, # Set to None to use the entire dataset
    "min_sentence_length": 2, # Minimum number of words in a sentence to be included (Reduced for more data)
    "latent_dim": 256, # Complexity of the model's memory (LSTM units)
    "dropout_rate": 0.3, # Helps prevent overfitting
    "epochs": 50, # Max number of training cycles (EarlyStopping will likely stop it sooner)
    "batch_size": 128, # Number of samples to process in each batch (Reduced for memory)
    "patience_early_stopping": 5, # How many epochs to wait for improvement before stopping
    "patience_lr_reduction": 3, # How many epochs to wait before reducing learning rate
    "ngram_size_for_json": 3 # Context words for the lightweight JSON model (2 words -> 1 suggestion)
}

# --- 1. Data Preparation and Preprocessing ---

def load_and_clean_data(filepath, num_samples, min_len):
    """Loads, cleans, and filters the Bhojpuri corpus from a text file with robust encoding handling."""
    print(f"Loading data from {filepath}...")
    lines = []
    try:
        # First, try the standard and best encoding for Devanagari script.
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f] # Process line by line

    except UnicodeDecodeError:
        # If UTF-8 fails, it indicates a potential encoding issue with the source file.
        print("WARNING: 'utf-8' decoding failed. This can happen if the corpus file was not saved with UTF-8 encoding.")
        print("Attempting to read the file with a more permissive encoding ('latin-1'), ignoring errors.")
        print("For best results, please re-save your corpus file with UTF-8 encoding.")
        try:
            # latin-1 is a fallback that reads all bytes; ignoring errors prevents crashes.
            with open(filepath, 'r', encoding='latin-1', errors='ignore') as f:
                 lines = [line.strip() for line in f] # Process line by line
        except Exception as e:
             print(f"FATAL: Could not read the file even with fallback encoding. Error: {e}")
             return []
    except FileNotFoundError:
        print(f"Error: Corpus file not found at {filepath}")
        return []
    except Exception as e:
        print(f"An unexpected error occurred while reading the file: {e}")
        return []

    if num_samples:
        lines = lines[:min(num_samples, len(lines))]

    cleaned_lines = []
    print("Cleaning and filtering data...")
    for i, line in enumerate(lines):
        # Print original line for debugging
        # if i < 10:
        #     print(f"Original line {i+1}: '{line}'")

        # Keep Devanagari characters, spaces, and a basic set of punctuation.
        # Remove English letters and numbers more explicitly.
        # Adjusted regex to be less aggressive, keeping more Devanagari-like characters and common punctuation
        line = re.sub(r'[a-zA-Z0-9]', '', line)
        # Allow a broader range of Devanagari characters and common symbols
        line = re.sub(r'[^\u0900-\u097F\s.,!?;:\"\'\-()।]', '', line) # Added '।' (Devanagari Danda)
        line = re.sub(r'\s+', ' ', line).strip()
        # Filter out sentences that are too short or become empty after cleaning.
        if line and len(line.split()) >= min_len:
            cleaned_lines.append(line)
        # else:
            # print(f"Filtered line {i+1} (length {len(line.split())}): '{line}'") # Debug filtered lines

    # Print sample cleaned lines for debugging
    # print("\nSample cleaned lines:")
    # for i, line in enumerate(cleaned_lines[:10]):
    #     print(f"Cleaned line {i+1}: '{line}'")

    print(f"Loaded and cleaned {len(cleaned_lines)} sentences (min length: {min_len} words).")
    return cleaned_lines

# --- 2. Keras Data Generator for Memory Efficiency ---

class AutocompleteDataGenerator(Sequence):
    """
    Generates data for Keras, creating batches on-the-fly to handle very large datasets
    without running out of memory.
    """
    def __init__(self, tokenizer, lines, batch_size):
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.vocab_size = len(self.tokenizer.word_index) + 1

        print("Generating n-gram sequences for the data generator...")
        # print(f"Input lines sample: {lines[:5]}") # Debug print

        self.sequences = []
        for i, line in enumerate(lines):
            token_list = self.tokenizer.texts_to_sequences([line])[0]
            # print(f"Token list for line {i+1} ('{line[:30]}...'): {token_list}") # Debug print token lists
            if token_list: # Only process if token_list is not empty
                # Create n-gram sequences of length 2 or more
                for j in range(len(token_list)):
                     # Create sequences ending at the current token
                     n_gram_sequence = token_list[:j+1]
                     if len(n_gram_sequence) > 1:
                         self.sequences.append(n_gram_sequence)


        print(f"Generated sequences count: {len(self.sequences)}") # Debug print


        if not self.sequences:
            raise ValueError("No valid sequences were generated. Check your data and cleaning process.")

        # Recalculate max_len from the generated sequences
        self.max_len = max(len(x) for x in self.sequences)
        print(f"Data generator initialized with {len(self.sequences)} sequences. Max sequence length: {self.max_len}")
        print("-" * 20) # Separator

    def __len__(self):
        return math.ceil(len(self.sequences) / self.batch_size)

    def __getitem__(self, idx):
        batch_sequences = self.sequences[idx * self.batch_size:(idx + 1) * self.batch_size]
        padded_sequences = pad_sequences(batch_sequences, maxlen=self.max_len, padding='pre')

        X = padded_sequences[:, :-1]
        y = padded_sequences[:, -1]

        # Ensure X has the correct shape (batch_size, max_len - 1)
        # If max_len is 1, X will be empty. This case should ideally be filtered earlier.
        # If max_len > 1, X will have shape (batch_size, max_len - 1)
        # We also need to ensure y is a 1D array of labels
        y = np.array(y)


        # Debug prints for batch data
        # print(f"Batch {idx}: X shape {X.shape}, y shape {y.shape}")
        # print(f"Batch {idx}: X sample {X[:2]}")
        # print(f"Batch {idx}: y sample {y[:2]}")


        return X, y

# --- 3. Model Definition ---

def build_autocomplete_model(input_length, vocab_size, latent_dim, dropout_rate):
    """Builds a powerful, bidirectional, stacked LSTM model."""
    print("Building the Bidirectional LSTM model...")

    inputs = Input(shape=(input_length,))
    embedding = Embedding(vocab_size, latent_dim, input_length=input_length)(inputs)

    # Using Bidirectional LSTMs allows the model to learn from both past and future context.
    x = Bidirectional(LSTM(latent_dim, return_sequences=True))(embedding)
    x = Dropout(dropout_rate)(x)

    x = Bidirectional(LSTM(latent_dim))(x)
    x = Dropout(dropout_rate)(x)

    # A dense layer to learn higher-level combinations of features.
    x = Dense(latent_dim, activation='relu')(x)
    outputs = Dense(vocab_size, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()
    return model

# --- 4. Prediction and Demo Function ---

def generate_next_words(seed_text, num_words_to_predict, model, tokenizer, max_len):
    """Uses the trained model to predict a sequence of words."""
    generated_text = seed_text
    for _ in range(num_words_to_predict):
        token_list = tokenizer.texts_to_sequences([generated_text])[0]
        # Pad the input sequence to the model's expected input length (max_len - 1)
        # Handle case where token_list is longer than model input length
        if len(token_list) > max_len - 1:
            token_list = token_list[-(max_len - 1):] # Take the last max_len - 1 tokens

        padded_token_list = pad_sequences([token_list], maxlen=max_len-1, padding='pre')

        # Predict probabilities for the next word
        predicted_probs = model.predict(padded_token_list, verbose=0)[0]
        # Get the index of the word with the highest probability
        predicted_index = np.argmax(predicted_probs)

        output_word = ""
        # Handle cases where the predicted index is not in the tokenizer's word index (e.g., padding token)
        if predicted_index in tokenizer.index_word:
             output_word = tokenizer.index_word[predicted_index]
        else:
             output_word = '<unk>' # Or some other placeholder for unknown words


        # Stop if the predicted word is a period (end of sentence marker we added)
        if output_word == '.':
            break

        # Append the predicted word to the generated text, but avoid adding period repeatedly
        if output_word != '.':
             generated_text += " " + output_word

    return generated_text


# --- 5. Exporting Suggestions for the Web App ---

def export_suggestions_json(lines, filename='suggestions.json', n=3):
    """Creates a simple N-gram statistical model and exports it as a JSON file."""
    print(f"Building a statistical {n}-gram model for the web app...")
    model = defaultdict(lambda: defaultdict(int))

    for line in lines:
        words = line.split()
        # Ensure there are enough words to form an n-gram of size n
        if len(words) >= n:
             for i in range(len(words) - n + 1):
                 key = tuple(words[i:i+n-1])
                 value = words[i+n-1]
                 model[key][value] += 1


    output_model = {}
    for key, next_words in model.items():
        context = " ".join(key)
        sorted_suggestions = sorted(next_words.items(), key=lambda item: item[1], reverse=True)
        output_model[context] = [word for word, count in sorted_suggestions[:5]]

    print(f"Exporting {len(output_model)} suggestion contexts to {filename}...")
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(output_model, f, ensure_ascii=False, indent=2)

# --- 6. Main Execution ---

if __name__ == "__main__":
    CORPUS_FILE = 'bhojpuri_corpus.txt'
    MODEL_SAVE_PATH = 'best_bhojpuri_autocomplete_model.h5'

    if not os.path.exists(CORPUS_FILE):
        print(f"'{CORPUS_FILE}' not found. Creating a small dummy file.")
        dummy_data = ["रउआ कइसे बानी", "हम ठीक बानी", "तोहार नाँव का ह", "आज मौसम बहुते सुहावन बा", "काल्ह हम पटना जाइब"]
        with open(CORPUS_FILE, 'w', encoding='utf-8') as f:
            f.write('\n'.join(dummy_data * 100))

    all_lines = load_and_clean_data(CORPUS_FILE, CONFIG["num_samples"], CONFIG["min_sentence_length"])

    if all_lines:
        export_suggestions_json(all_lines, n=CONFIG["ngram_size_for_json"])

        # Initialize tokenizer with a custom filter that keeps Devanagari characters, spaces, and basic punctuation
        # By setting filters to an empty string, we prevent the tokenizer from removing any characters
        # based on its default punctuation list. Tokenization will primarily be based on whitespace.
        tokenizer = Tokenizer(filters='', oov_token='<unk>')
        tokenizer.fit_on_texts(all_lines)

        # Split data for training and validation to monitor for overfitting
        train_size = int(len(all_lines) * 0.9)
        train_lines = all_lines[:train_size]
        val_lines = all_lines[train_size:]

        # Check if there are enough lines for training and validation after splitting
        if not train_lines:
            print("Error: No training lines available after splitting.")
        elif not val_lines:
             print("Error: No validation lines available after splitting.")
        else:
            try:
                train_generator = AutocompleteDataGenerator(tokenizer, train_lines, CONFIG["batch_size"])
                val_generator = AutocompleteDataGenerator(tokenizer, val_lines, CONFIG["batch_size"])

                # Ensure generators created sequences before proceeding
                if len(train_generator) > 0 and len(val_generator) > 0:

                    model_input_length = train_generator.max_len - 1
                    model = build_autocomplete_model(model_input_length, train_generator.vocab_size, CONFIG["latent_dim"], CONFIG["dropout_rate"])

                    # --- Professional Training with Callbacks ---
                    callbacks = [
                        EarlyStopping(monitor='val_loss', patience=CONFIG["patience_early_stopping"], restore_best_weights=True),
                        ModelCheckpoint(filepath=MODEL_SAVE_PATH, save_best_only=True, monitor='val_loss'),
                        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=CONFIG["patience_lr_reduction"])
                    ]

                    print("\n--- Starting Deep Learning Model Training ---")
                    model.fit(
                        train_generator,
                        validation_data=val_generator,
                        epochs=CONFIG["epochs"],
                        callbacks=callbacks,
                        verbose=1
                    )

                    # Save the tokenizer for prediction.
                    with open('tokenizer.json', 'w', encoding='utf-8') as f:
                        f.write(json.dumps(tokenizer.to_json(), ensure_ascii=False))

                    print(f"\n--- Training Complete! Best model saved to {MODEL_SAVE_PATH} ---")

                    # --- Live Prediction Demo ---
                    print("\n--- Running Live Prediction Demo ---")
                    # Load the best model for prediction
                    best_model = load_model(MODEL_SAVE_PATH)
                    seed_texts = ["हम ठीक", "आज मौसम", "रउआ कइसे"]
                    # Ensure the max_len used for prediction matches the max_len from the training generator
                    # If training data was empty, train_generator.max_len will be 0, causing issues.
                    # Use the max_len calculated from the training generator if available, otherwise handle.
                    prediction_max_len = train_generator.max_len if len(train_generator) > 0 else 10 # Default max_len for prediction


                    for seed in seed_texts:
                        prediction = generate_next_words(seed, 5, best_model, tokenizer, prediction_max_len)
                        print(f'Seed: "{seed}" ==> Prediction: "{prediction}"')

                    print("\nYou can now open 'autocomplete_app.html' in your browser.")
                else:
                     print("Error: Data generators did not produce enough sequences for training.")

            except ValueError as e:
                 print(f"Error during data generator initialization or training: {e}")
            except Exception as e:
                 print(f"An unexpected error occurred during model training or prediction: {e}")