import warnings
import os

# 1. SILENCE NUMPY / PYTHON 3.14 WARNINGS
os.environ["PY_IGNORE_IMPORTLIB_BOOTSTRAP_WARN"] = "1"
warnings.filterwarnings("ignore", category=RuntimeWarning)

import sounddevice as sd
import numpy as np
import time, webbrowser, random, shutil
import speech_recognition as sr
import pyttsx3
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from transformers import pipeline

# --- 1. CONFIGURATION ---
SAMPLING_RATE = 16000
DURATION = 3            
COOLDOWN_PERIOD = 6     
MODEL_DIR = "./local_models"

CLIENT_ID = "PUT CLIENT ID"
CLIENT_SECRET = "PUT CLIENT SECRET"
REDIRECT_URI = "http://127.0.0.1:8888/callback"

# --- 2. INITIALIZATION ---
print("🚀 Vibe-Engine 3.10 (Fixed Hindi Playback)...")

sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
    client_id=CLIENT_ID, client_secret=CLIENT_SECRET,
    redirect_uri=REDIRECT_URI,
    scope="user-modify-playback-state user-read-playback-state"
))

recognizer = sr.Recognizer()
engine = pyttsx3.init()

def load_or_save_model(task, model_name, save_folder):
    path = os.path.join(MODEL_DIR, save_folder)
    if os.path.exists(path) and len(os.listdir(path)) > 0:
        return pipeline(task, model=path)
    pipe = pipeline(task, model=model_name)
    os.makedirs(path, exist_ok=True)
    pipe.model.save_pretrained(path)
    return pipe

audio_classifier = load_or_save_model("audio-classification", "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition", "audio_emotion")
sarcasm_detector = load_or_save_model("text-classification", "helinivan/english-sarcasm-detector", "sarcasm_text")

# --- 3. REFINED HINDI-ONLY PLAYBACK ---

def play_vibe(mood):
    # Using more common Hindi playlist-style keywords for higher search success
    mood_map = {
        "happy": "Bollywood Party Hits", 
        "sad": "Hindi Heartbreak Sad",
        "angry": "Hindi Rock Energetic", 
        "calm": "Bollywood Chill Lofi",
        "bhakti": "Hindi Bhajan Bhakti", 
        "neutral": "New Hindi Songs Top Hits",
        "sarcasm": "Hindi Comedy Funny" # Sarcasm is hard to find, comedy is better
    }
    
    # We remove 'genre:hindi' and use 'Hindi' or 'Bollywood' as a keyword instead
    query = mood_map.get(mood, "Top Hindi Songs")
    
    try:
        devices = sp.devices()
        active_device = next((d for d in devices['devices'] if d['is_active']), None)
        
        # Increased limit to 10 to provide more variety
        results = sp.search(q=query, limit=10, type='track')
        if not results['tracks']['items']:
            print(f"❌ Could not find tracks for query: {query}")
            return False
        
        track = random.choice(results['tracks']['items'])
        track_uri = track['uri']
        
        if active_device:
            print(f"🎵 Now Playing on {active_device['name']}: {track['name']}")
            sp.start_playback(device_id=active_device['id'], uris=[track_uri])
        else:
            print("⚠️ Device Inactive. Opening in Browser Fallback...")
            webbrowser.open(track['external_urls']['spotify'])
            
        return True
    except Exception as e:
        print(f"❌ Spotify Playback Error: {e}")
        return False

# --- 4. MAIN LOOP ---

def main():
    print("\n✅ System Ready. IMPORTANT: Press play on any Hindi song in your Spotify app first!")
    current_mood = None
    last_action_time = 0

    try:
        while True:
            print("\nListening...")
            rec = sd.rec(int(DURATION * SAMPLING_RATE), samplerate=SAMPLING_RATE, channels=1, dtype='float32')
            sd.wait()
            audio_data = rec.flatten()
            
            # Speech to Text
            audio_int16 = (audio_data * 32767).astype(np.int16)
            audio_src = sr.AudioData(audio_int16.tobytes(), SAMPLING_RATE, 2)
            try: text = recognizer.recognize_google(audio_src); print(f"Heard: '{text}'")
            except: text = ""

            # Hybrid Detection
            new_mood = "neutral"
            if text:
                t = text.lower()
                if any(w in t for w in ["bhakti", "bhajan", "ram", "god"]): new_mood = "bhakti"
                elif any(w in t for w in ["happy", "mazza", "party", "khush"]): new_mood = "happy"
                elif any(w in t for w in ["sad", "dukh", "dard", "low"]): new_mood = "sad"
                else:
                    try:
                        s = sarcasm_detector(text)[0]
                        if s['label'] == 'LABEL_1' and s['score'] > 0.9: new_mood = "sarcasm"
                    except: pass
            
            if new_mood == "neutral":
                try: 
                    res = audio_classifier(audio_data)[0]['label'].lower()
                    mapping = {"joy": "happy", "disgust": "sad", "fear": "sad", "anger": "angry"}
                    new_mood = mapping.get(res, "neutral")
                except: new_mood = "neutral"

            print(f"Vibe: {new_mood}")

            # Act if mood changed or 60s passed
            if (new_mood != current_mood or (time.time() - last_action_time > 60)):
                if time.time() - last_action_time > COOLDOWN_PERIOD:
                    print(f"--- Triggering Hindi {new_mood} Vibes ---")
                    if play_vibe(new_mood):
                        current_mood = new_mood
                        last_action_time = time.time()

    except KeyboardInterrupt: print("\nStopped.")

if __name__ == "__main__":
    main()  