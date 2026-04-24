import os
import re
import yt_dlp
import torch
from youtube_transcript_api import YouTubeTranscriptApi
from transformers import pipeline
from deep_translator import GoogleTranslator

def extract_video_id(url):
    """Extracts the video ID from a YouTube URL."""
    # Match standard youtube.com and youtu.be URLs
    match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11}).*", url)
    return match.group(1) if match else None

def get_youtube_transcript(video_url):
    """
    Attempts to fetch captions using the youtube_transcript_api.
    Will translate to English if the captions are in another language.
    Returns (transcript_text, True) if successful, otherwise (None, False).
    """
    video_id = extract_video_id(video_url)
    if not video_id:
        raise ValueError("Invalid YouTube URL.")
    
    try:
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        transcript = None
        
        # Prefer English if available natively
        try:
            transcript = transcript_list.find_transcript(['en'])
        except:
            # Fallback to the first available transcript
            for t in transcript_list:
                transcript = t
                break
        
        if not transcript:
            return None, False
            
        # Translate to English if needed
        if transcript.language_code != 'en':
            transcript = transcript.translate('en')
            
        transcript_data = transcript.fetch()
        text = " ".join([item['text'] for item in transcript_data])
        
        return text, True
    except Exception as e:
        print(f"Transcript extraction failed: {e}")
        return None, False

def download_audio(video_url, output_path="temp_audio"):
    """
    Downloads the audio stream from a YouTube video safely.
    It does not use postprocessors to avoid throwing ffmpeg errors.
    Returns the path to the downloaded file.
    """
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': f'{output_path}.%(ext)s',
        'quiet': True,
        'noplaylist': True,
    }
    
    # First, clean up old temp_audio files
    for f in os.listdir("."):
        if f.startswith(output_path):
            try:
                os.remove(f)
            except:
                pass
                
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info_dict = ydl.extract_info(video_url, download=True)
        ext = info_dict.get('ext', 'webm')
        return f"{output_path}.{ext}"

def transcribe_audio(audio_path):
    """
    Transcribes audio using Whisper model. 
    It forces an English translation for consistency.
    """
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading Whisper pipeline on {device}...")
    
    # Using tiny for speed here, but it works identically for base/small/medium
    whisper_pipe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-base",
        device=device,
        chunk_length_s=30,
        batch_size=8
    )
    
    print("Starting transcription...")
    # Use av or torchaudio decoding natively via transformers
    # Task=translate ensures output is always english
    result = whisper_pipe(audio_path, generate_kwargs={"task": "translate"})
    return result["text"]

def split_text_into_chunks(text, max_words=600):
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunks.append(" ".join(words[i:i + max_words]))
    return chunks

def summarize_text(text, style="Detailed"):
    """
    Summarizes text using BART. Chunks the text to avoid token limits.
    Handles 'Short', 'Detailed', and 'Bullet Points' styles.
    """
    device = 0 if torch.cuda.is_available() else -1
    print(f"Loading BART summarization pipeline on {device}...")
    
    summarizer = pipeline(
        "summarization", 
        model="facebook/bart-large-cnn", 
        device=device
    )
    
    chunks = split_text_into_chunks(text, max_words=600)
    summaries = []
    
    print(f"Summarizing {len(chunks)} chunks...")
    for chunk in chunks:
        input_len = len(chunk.split())
        if input_len < 30:
            summaries.append(chunk)
            continue
            
        if style == "Short":
            max_len = min(60, max(30, int(input_len * 0.3)))
            min_len = min(20, int(input_len * 0.1))
        else: # Detailed or Bullet Points
            max_len = min(150, max(50, int(input_len * 0.6)))
            min_len = min(30, int(input_len * 0.1))
            
        summary = summarizer(chunk, max_length=max_len, min_length=min_len, do_sample=False)
        summaries.append(summary[0]['summary_text'])
    
    combined_summary = " ".join(summaries)
    
    if len(summaries) > 4:
        print("Performing secondary summarization pass...")
        final_chunks = split_text_into_chunks(combined_summary, max_words=800)
        final_summaries = []
        for chunk in final_chunks:
            input_len = len(chunk.split())
            if input_len < 30:
                final_summaries.append(chunk)
                continue
            
            if style == "Short":
                max_len = min(100, int(input_len * 0.4))
                min_len = min(30, int(input_len * 0.1))
            else:
                max_len = min(200, int(input_len * 0.7))
                min_len = min(40, int(input_len * 0.2))
                
            res = summarizer(chunk, max_length=max_len, min_length=min_len, do_sample=False)
            final_summaries.append(res[0]['summary_text'])
        combined_summary = " ".join(final_summaries)
        
    if style == "Bullet Points":
        # Format sentences as bullet points
        sentences = combined_summary.replace("! ", "!. ").replace("? ", "?. ").split(". ")
        bullets = []
        for s in sentences:
            if len(s.strip()) > 5:
                bullets.append(f"• {s.strip()}")
        return "\n".join(bullets)
        
    return combined_summary

def translate_summary(text, target_lang="English"):
    """Translates the summary to the user's requested language using deep-translator"""
    if target_lang.lower() == "english":
        return text
        
    print(f"Translating summary to {target_lang}...")
    try:
        lang_dict = {
            "hindi": "hi", "spanish": "es", "french": "fr", 
            "german": "de", "chinese": "zh-CN", "arabic": "ar",
            "russian": "ru", "portuguese": "pt", "japanese": "ja"
        }
        
        target_code = lang_dict.get(target_lang.lower(), "hi")
        translator = GoogleTranslator(source='auto', target=target_code)
        
        paragraphs = text.split('\n')
        translated_paragraphs = []
        for p in paragraphs:
            if len(p.strip()) > 0:
                translated_paragraphs.append(translator.translate(p))
            else:
                translated_paragraphs.append("")
                
        return "\n".join(translated_paragraphs)
    except Exception as e:
        print(f"Translation failed: {e}")
        return text + f"\n\n*(Translation failed: {str(e)})*"
