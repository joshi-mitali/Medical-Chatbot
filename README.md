# Medical Assistant Chatbot 🏥

A robust, AI-powered conversational interface designed to assist users with general health concerns and inquiries. Utilizing Deep Learning and Natural Language Processing, this chatbot aims to simulate a telehealth assistant.

*Disclaimer: This chatbot is intended for informational and educational purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of a qualified healthcare provider with any questions you may have regarding a medical condition.*

## 🌟 Features
- **Intelligent Response Generation:** Built using bidirectional LSTMs to process user intent and generate context-appropriate responses.
- **Natural Language Processing:** Leverages `nltk` and `gensim` (Word2Vec) for robust semantic interpretation of health-focused text.
- **Beautiful UI:** Developed with Streamlit components and elegant custom CSS adjustments for a clean, accessible user experience.
- **Confidence Scoring:** Validates the strength of its intent prediction to manage uncertainty safely.

## 📂 Project Structure
```text
Medical_Chatbot/
│
├── app.py                # Main Streamlit application
├── requirements.txt      # Required Python dependencies
├── data/
│   └── intents.json      # Structured intent patterns and responses
└── models/
    └── telehealth_lstm_chatbot_model.h5  # Trained Keras model weights
```

## 🛠️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/joshi-mिटल/Medical-Chatbot.git
cd Medical-Chatbot
```

### 2. Install dependencies
Ensure that you have Python 3.8+ installed, then install the required packages:
```bash
pip install -r requirements.txt
```

### 3. Run the application
Launch the Streamlit interface using the following command:
```bash
streamlit run app.py
```
This will open the chatbot UI in your default web browser on `localhost:8501`.

## 🧠 Technologies Used
- [Streamlit](https://streamlit.io/)
- [TensorFlow / Keras](https://www.tensorflow.org/)
- [NLTK](https://www.nltk.org/)
- [Gensim](https://radimrehurek.com/gensim/)
- [Scikit-learn](https://scikit-learn.org/)
