import streamlit as st
import numpy as np
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = tf.keras.models.load_model("model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_seq_len = 10  # adjust if needed

def predict_top_k(text, k=3):
    token_list = tokenizer.texts_to_sequences([text])[0]
    token_list = pad_sequences([token_list], maxlen=max_seq_len-1, padding='pre')
    
    preds = model.predict(token_list, verbose=0)[0]
    top_k_idx = preds.argsort()[-k:][::-1]
    
    results = []
    for idx in top_k_idx:
        for word, index in tokenizer.word_index.items():
            if index == idx:
                results.append(word)
                break
                
    return results

st.title("🛒 E-commerce Search Auto-Suggestion")

query = st.text_input("Search product:")

if query:
    suggestions = predict_top_k(query, 3)
    for s in suggestions:
        st.write("👉", query + " " + s)