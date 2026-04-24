import streamlit as st
import time
import os
from utils import get_youtube_transcript, download_audio, transcribe_audio, summarize_text, translate_summary

st.set_page_config(page_title="Magic Summarizer", page_icon="✨", layout="centered")

def inject_custom_css():
    st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #1f1c2c, #928DAB);
        color: white;
    }
    
    /* Header Styling */
    h1 {
        font-weight: 800 !important;
        background: -webkit-linear-gradient(45deg, #a8ff78 0%, #78ffd6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding-top: 10px;
    }
    
    p.subtitle {
        text-align: center;
        color: #eaeaea;
        font-size: 1.2em;
        margin-bottom: 2em;
        font-weight: 400;
    }
    
    /* Glassmorphism Containers */
    .css-1n76uvr, .css-18e3th9, .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.05) !important;
        color: white !important;
    }

    [data-testid="stTextInput"] label {
        color: white !important;
        font-weight: 600 !important;
        font-size: 16px;
    }
    
    /* Button Animation */
    .stButton>button {
        background: linear-gradient(90deg, #FAD961 0%, #F76B1C 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        font-weight: 800;
        font-size: 16px;
        transition: all 0.3s ease;
        width: 100%;
        margin-top: 20px;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0px 8px 15px rgba(247, 107, 28, 0.4);
        color: white;
    }
    
    /* Custom markdown box for summary */
    .summary-box {
        background: rgba(0, 0, 0, 0.2);
        border-left: 4px solid #78ffd6;
        padding: 20px;
        border-radius: 8px;
        margin-top: 20px;
        font-size: 1.1em;
        line-height: 1.6;
        animation: fadeIn 0.8s ease-in-out;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
    """, unsafe_allow_html=True)

def main():
    inject_custom_css()
    
    st.markdown("<h1>⚡ Ai Summarizer</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Instant Multilingual Summaries Powered by AI</p>", unsafe_allow_html=True)
    
    url = st.text_input("🔗 Paste YouTube URL:", placeholder="https://www.youtube.com/watch?v=...")
    
    col1, col2 = st.columns(2)
    with col1:
        style = st.selectbox("📝 Summary Style", ["Short", "Detailed", "Bullet Points"], index=1)
    with col2:
        lang = st.selectbox("🌐 Output Language", ["English", "Hindi", "Spanish", "French", "German", "Chinese", "Arabic", "Russian", "Portuguese", "Japanese"], index=0)
    
    if st.button("✨ Summarize Video"):
        if url.strip() == "":
            st.error("Please enter a valid YouTube URL to get started.")
            return

        try:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Step 1: Transcripts
            status_text.markdown("### 🔍 Extracting context (1/3)")
            transcript_text, has_captions = get_youtube_transcript(url)
            progress_bar.progress(33)
            
            if has_captions:
                st.success("📝 Found Native/Auto-generated Captions!")
                text_to_summarize = transcript_text
            else:
                st.warning("⚠️ No captions available. Initiating audio processing (fallback)...")
                
                status_text.markdown("### 📥 Downloading audio (1.5/3)")
                with st.spinner("Downloading highest quality bit-stream..."):
                    audio_path = download_audio(url)
                
                status_text.markdown("### 🎙️ Processing audio via Whisper AI (2/3)")
                with st.spinner("Transcribing and translating locally (can take several minutes)..."):
                    text_to_summarize = transcribe_audio(audio_path)
                    
                # Cleanup downloaded file
                try:
                    os.remove(audio_path)
                except:
                    pass
                
            progress_bar.progress(66)
            
            word_count = len(text_to_summarize.split())
            if word_count < 20:
                st.warning("The extracted context is extremely short. The summary might not be meaningful.")
            
            # Step 2: Summarization
            status_text.markdown("### 🧠 Distilling knowledge via BART (3/3)")
            with st.spinner(f"Compiling the {style.lower()} summary..."):
                summary = summarize_text(text_to_summarize, style=style)
                
            if lang != "English":
                status_text.markdown(f"### 🌍 Translating to {lang}...")
                with st.spinner(f"Translating summary into {lang}..."):
                    summary = translate_summary(summary, target_lang=lang)
                
            progress_bar.progress(100)
            status_text.empty()
            
            # Final UI
            st.markdown(f"<div class='summary-box'><b>Summary:</b><br><br>{summary}</div>", unsafe_allow_html=True)
            st.balloons()
            
        except Exception as e:
            st.error(f"❌ An error occurred during processing:\n\n{str(e)}")

if __name__ == "__main__":
    main()
