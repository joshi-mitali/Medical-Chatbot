import streamlit as st
import json
import random
import numpy as np
import nltk
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from gensim.models import Word2Vec

# Page configuration
st.set_page_config(
    page_title="Medical Assistant Chatbot",
    page_icon="🏥",
    layout="centered"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stTextInput > div > div > input {
        background-color: white;
    }
    .chat-message {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #e3f2fd;
        align-items: flex-end;
    }
    .bot-message {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
    }
    .confidence-badge {
        font-size: 0.8rem;
        color: #666;
        margin-top: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state for chat history
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False

@st.cache_resource
def load_chatbot_model():
    """Load the trained model and preprocessing objects"""
    try:
        # Load intents data
        with open('data/intents.json') as json_file:
            data = json.load(json_file)
        
        # Recreate preprocessing objects
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        
        sentences, y, labels = [], [], []
        for intent in data['intents']:
            for pattern in intent['patterns']:
                sentences.append(nltk.word_tokenize(pattern.lower()))
                y.append(intent['tag'])
                if intent['tag'] not in labels:
                    labels.append(intent['tag'])
        
        # Train Word2Vec model
        word2vec = Word2Vec(sentences, min_count=1, vector_size=100, window=5, sg=1, epochs=100)
        vocab = list(word2vec.wv.index_to_key)
        word_to_idx = {word: idx+1 for idx, word in enumerate(vocab)}
        
        # Get max_len from sequences
        X_sequences = []
        for sentence in sentences:
            sequence = [word_to_idx.get(word, 0) for word in sentence]
            X_sequences.append(sequence)
        max_len = max([len(seq) for seq in X_sequences])
        
        # Encode labels
        label_encoder = LabelEncoder()
        label_encoder.fit(y)
        
        # Load model without compiling (backward compatible)
        with tf.keras.utils.custom_object_scope({}):
            model = load_model('models/telehealth_lstm_chatbot_model.h5', compile=False)
        
        # Recompile the model
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        return model, word_to_idx, label_encoder, max_len, data['intents']
        
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None, None, None, None, None

def predict_intent(text, model, word_to_idx, label_encoder, max_len):
    """Predict the intent from user input"""
    try:
        tokens = nltk.word_tokenize(text.lower())
        sequence = [word_to_idx.get(word, 0) for word in tokens]
        padded = pad_sequences([sequence], maxlen=max_len, padding='post')
        probabilities = model.predict(padded, verbose=0)[0]
        intent_idx = np.argmax(probabilities)
        confidence = probabilities[intent_idx]
        intent = label_encoder.inverse_transform([intent_idx])[0]
        return intent, confidence
    except Exception as e:
        st.error(f"Error predicting intent: {str(e)}")
        return "error", 0.0

def get_response(user_input, model, word_to_idx, label_encoder, max_len, intent_data, confidence_threshold=0.5):
    """Generate response based on predicted intent"""
    intent, confidence = predict_intent(user_input, model, word_to_idx, label_encoder, max_len)
    
    if intent == "error":
        return "Sorry, I encountered an error processing your message.", intent, confidence
    
    if confidence < confidence_threshold:
        return "I'm not sure I understood that. Could you rephrase?", intent, confidence
    
    for intent_info in intent_data:
        if intent_info['tag'] == intent:
            response = random.choice(intent_info['responses'])
            return response, intent, confidence
    
    return "I'm not sure how to respond to that.", intent, confidence

# Main app
def main():
    st.title("🏥 Medical Assistant Chatbot")
    st.markdown("### Ask me about your health concerns")
    st.markdown("---")
    
    # Load model
    with st.spinner("Loading chatbot model..."):
        model, word_to_idx, label_encoder, max_len, intent_data = load_chatbot_model()
    
    if model is None:
        st.error("Failed to load the chatbot model. Please ensure 'models/telehealth_lstm_chatbot_model.h5' and 'data/intents.json' are in the correct directories.")
        st.info("Make sure you have saved the model in Colab using: `model.save('models/telehealth_lstm_chatbot_model.h5', save_format='h5')`")
        return
    
    st.session_state.model_loaded = True
    st.success("✅ Model loaded successfully!")
    
    # Sidebar with information
    with st.sidebar:
        st.header("ℹ️ About")
        st.info(
            "This is an AI-powered medical assistant chatbot trained on common health concerns. "
            "It can help provide general health information and advice."
        )
        st.warning("⚠️ **Disclaimer**: This chatbot provides general information only. "
                   "Always consult healthcare professionals for medical advice.")
        
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
        
        st.markdown("---")
        st.markdown("### 📊 Model Information")
        st.markdown(f"- **Intents**: {len(intent_data)}")
        st.markdown(f"- **Vocabulary Size**: {len(word_to_idx)}")
        st.markdown(f"- **Max Sequence Length**: {max_len}")
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for chat in st.session_state.chat_history:
            # User message
            st.markdown(f"""
                <div class="chat-message user-message">
                    <b>You:</b> {chat['user']}
                </div>
            """, unsafe_allow_html=True)
            
            # Bot message
            st.markdown(f"""
                <div class="chat-message bot-message">
                    <b>Bot:</b> {chat['bot']}
                    <div class="confidence-badge">
                        Intent: {chat['intent']} | Confidence: {chat['confidence']:.2%}
                    </div>
                </div>
            """, unsafe_allow_html=True)
    
    # Input area
    st.markdown("---")
    col1, col2 = st.columns([5, 1])
    
    with col1:
        user_input = st.text_input(
            "Type your message here...", 
            key="user_input", 
            label_visibility="collapsed",
            placeholder="Type your health concern here..."
        )
    
    with col2:
        send_button = st.button("Send 📤", use_container_width=True)
    
    # Process user input
    if send_button and user_input.strip():
        with st.spinner("Thinking..."):
            response, intent, confidence = get_response(
                user_input, model, word_to_idx, label_encoder, max_len, intent_data
            )
        
        # Add to chat history
        st.session_state.chat_history.append({
            'user': user_input,
            'bot': response,
            'intent': intent,
            'confidence': confidence
        })
        
        # Rerun to update chat display
        st.rerun()
    
    # Quick action buttons
    if not st.session_state.chat_history:
        st.markdown("### 💡 Try asking about:")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🤒 Fever symptoms"):
                response, intent, confidence = get_response(
                    "I have a fever", model, word_to_idx, label_encoder, max_len, intent_data
                )
                st.session_state.chat_history.append({
                    'user': "I have a fever",
                    'bot': response,
                    'intent': intent,
                    'confidence': confidence
                })
                st.rerun()
        
        with col2:
            if st.button("🤕 Headache"):
                response, intent, confidence = get_response(
                    "I have a headache", model, word_to_idx, label_encoder, max_len, intent_data
                )
                st.session_state.chat_history.append({
                    'user': "I have a headache",
                    'bot': response,
                    'intent': intent,
                    'confidence': confidence
                })
                st.rerun()
        
        with col3:
            if st.button("💊 Medication info"):
                response, intent, confidence = get_response(
                    "Tell me about medications", model, word_to_idx, label_encoder, max_len, intent_data
                )
                st.session_state.chat_history.append({
                    'user': "Tell me about medications",
                    'bot': response,
                    'intent': intent,
                    'confidence': confidence
                })
                st.rerun()

if __name__ == "__main__":
    main()