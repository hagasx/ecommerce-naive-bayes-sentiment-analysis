import streamlit as st
import pickle
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from src.preprocess import preprocess_text
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer

# Page Config
st.set_page_config(
    page_title="Analisis Sentimen E-Commerce",
    page_icon="🛍️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .stTextArea textarea { font-size: 16px; }
    .stButton button { background-color: #FF4B4B; color: white; font-weight: bold; }
    .result-box {
        padding: 20px; border-radius: 10px; margin-top: 20px;
        text-align: center; font-size: 24px; font-weight: bold;
    }
    .positif { background-color: #d4edda; color: #155724; }
    .negatif { background-color: #f8d7da; color: #721c24; }
    .netral { background-color: #fff3cd; color: #856404; }
</style>
""", unsafe_allow_html=True)

# Load Model
@st.cache_resource
def load_model():
    model_path = os.path.join("models", "sentiment_model.pkl")
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
    else:
        model = None

    metrics = None
    metrics_path = os.path.join("models", "metrics.pkl")
    if os.path.exists(metrics_path):
        with open(metrics_path, 'rb') as f:
            metrics = pickle.load(f)
            
    return model, metrics

model, metrics = load_model()

# Helper: Generate WordCloud
def plot_wordcloud(text, title):
    wc = WordCloud(width=800, height=400, background_color='white', colormap='viridis').generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis("off")
    ax.set_title(title, fontsize=16)
    return fig

# Helper: Explain Prediction
def explain_prediction(text, model, vec):
    """
    Returns the top contributing words for the predicted class.
    """
    processed = preprocess_text(text)
    features = vec.transform([processed])
    feature_names = vec.get_feature_names_out()
    
    # Get log probabilities for each class
    log_probs = model.feature_log_prob_
    classes = model.classes_
    
    # Predict to get the class index
     # Handle edge case where input might not have any features in vocabulary
    if features.nnz == 0:
        return []

    prediction_idx = model.predict(features)[0]
    predicted_class = prediction_idx
    
    # Get index of predicted class in classes array
    class_idx = list(classes).index(predicted_class)
    
    # Get feature indices from the input text
    feature_indices = features.nonzero()[1]
    
    # Calculate contribution: prob(word|class)
    contributions = []
    for idx in feature_indices:
        word = feature_names[idx]
        score = log_probs[class_idx][idx]
        contributions.append((word, score))
        
    # Sort by score (higher is better/more probable for this class)
    contributions.sort(key=lambda x: x[1], reverse=True)
    return contributions

# Sidebar
st.sidebar.title("Navigasi")
menu = st.sidebar.radio("Pilih Menu:", ["Single Prediction", "Batch Analysis (CSV)", "Model Insights"])

st.sidebar.markdown("---")
st.sidebar.info("Aplikasi Analisis Sentimen E-Commerce dengan Naive Bayes.")

# --- PAGE: SINGLE PREDICTION ---
if menu == "Single Prediction":
    st.title("🛍️ Single Prediction")
    st.markdown("Analisis satu per satu ulasan pelanggan.")

    user_input = st.text_area("Masukkan teks ulasan:", placeholder="Barang bagus banget, pengiriman cepat!")

    if st.button("Analisis Sentimen"):
        if not user_input.strip():
            st.warning("Masukkan teks terlebih dahulu.")
        elif model is None:
            st.error("Model tidak ditemukan. Jalankan training dulu.")
        else:
            processed_text = preprocess_text(user_input)
            prediction = model.predict([processed_text])[0]
            probs = model.predict_proba([processed_text])[0]
            confidence = max(probs)

            # Explain Prediction
            st.markdown("---")
            st.subheader("🔍 Mengapa prediksi ini?")
            st.write(f"Kata-kata yang paling berkontribusi untuk sentimen **{prediction.upper()}**:")
            
            # Access vectorizer from pipeline
            vectorizer = model.named_steps['tfidf']
            classifier = model.named_steps['clf']
            
            contributions = explain_prediction(user_input, classifier, vectorizer)
            
            # Display as columns
            cols = st.columns(min(len(contributions), 5))
            for i, (word, score) in enumerate(contributions[:5]):
                with cols[i]:
                    st.metric(label=word, value=f"{score:.2f}")

            # Probabilities Chart
            classes = model.classes_
            prob_df = pd.DataFrame(probs, index=classes, columns=["Probabilitas"])
            st.bar_chart(prob_df)
            
            # WordCloud of Input
            st.subheader("WordCloud Ulasan Ini")
            st.pyplot(plot_wordcloud(user_input, "WordCloud Input"))

# --- PAGE: BATCH ANALYSIS ---
elif menu == "Batch Analysis (CSV)":
    st.title("📂 Batch Analysis")
    st.markdown("Upload file CSV berisi ulasan untuk dianalisis sekaligus.")

    uploaded_file = st.file_uploader("Upload CSV (Pastikan ada kolom 'text')", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if 'text' not in df.columns:
                st.error("File CSV harus memiliki kolom bernama 'text'.")
            elif model is None:
                st.error("Model belum dilatih.")
            else:
                st.write(f"**Total Data:** {len(df)} baris")
                
                # Predict
                if st.button("Proses Analisis"):
                    with st.spinner("Sedang menganalisis..."):
                        df['processed_text'] = df['text'].astype(str).apply(preprocess_text)
                        df['prediction'] = model.predict(df['processed_text'])
                        
                        st.success("Selesai!")
                        st.dataframe(df[['text', 'prediction']])
                        
                        # Statistics
                        st.markdown("### Statistik Ringkas")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write(df['prediction'].value_counts())
                        with col2:
                            st.bar_chart(df['prediction'].value_counts())

                        # Download
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            "Download Hasil (CSV)",
                            csv,
                            "hasil_analisis.csv",
                            "text/csv",
                            key='download-csv'
                        )
                        
                        # WordCloud per Sentiment from Batch
                        st.markdown("### WordCloud dari Data Upload")
                        sentiments = df['prediction'].unique()
                        for s in sentiments:
                            subset = df[df['prediction'] == s]
                            text_combined = " ".join(subset['processed_text'].tolist())
                            if text_combined:
                                st.pyplot(plot_wordcloud(text_combined, f"WordCloud: {s.upper()}"))

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")

# --- PAGE: MODEL INSIGHTS ---
elif menu == "Model Insights":
    st.title("📊 Model Insights")
    st.markdown("Visualisasi performa model dan data training.")
    
    # 1. Model Performance (New)
    if metrics:
        st.subheader("Performa Model (Data Test)")
        col_acc, col_f1 = st.columns(2)
        
        with col_acc:
            st.metric("Akurasi Model", f"{metrics['accuracy']:.2%}")
        
        with col_f1:
            # Display detailed report as dataframe
            report_df = pd.DataFrame(metrics['classification_report']).transpose()
            st.write("**Classification Report:**")
            st.dataframe(report_df.style.format("{:.2f}"))

        st.write("**Confusion Matrix:**")
        fig_cm, ax_cm = plt.subplots(figsize=(6, 4))
        sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues', 
                    xticklabels=metrics['classes'], yticklabels=metrics['classes'], ax=ax_cm)
        ax_cm.set_ylabel('Aktual')
        ax_cm.set_xlabel('Prediksi')
        st.pyplot(fig_cm)
        st.markdown("---")
    else:
        st.warning("Metrics belum tersedia. Silakan retrain model.")

    if os.path.exists("data/reviews.csv"):
        df_train = pd.read_csv("data/reviews.csv")
        st.write(f"**Total Data Training:** {len(df_train)}")
        
        # Class Distribution
        st.subheader("Distribusi Sentimen")
        st.bar_chart(df_train['label'].value_counts())

        # WordClouds
        st.subheader("WordCloud Global")
        
        # Preprocess on the fly just for viz
        df_train['processed'] = df_train['text'].astype(str).apply(preprocess_text)
        
        all_text = " ".join(df_train['processed'].tolist())
        st.pyplot(plot_wordcloud(all_text, "Semua Kata"))

        st.subheader("WordCloud per Sentimen")
        cols = st.columns(3)
        sentiments = ['positif', 'negatif', 'netral']
        
        for i, s in enumerate(sentiments):
            subset = df_train[df_train['label'] == s]
            if not subset.empty:
                text_s = " ".join(subset['processed'].tolist())
                with cols[i]:
                    st.pyplot(plot_wordcloud(text_s, f"Sentimen: {s.upper()}"))
    else:
        st.warning("Data training tidak ditemukan.")
