import os
import uuid
import wave
import json
from flask import Flask, request, render_template, jsonify, send_from_directory
from werkzeug.utils import secure_filename

from pydub import AudioSegment
import librosa
import numpy as np

# OPTIONAL: Vosk
try:
    from vosk import Model, KaldiRecognizer
    VOSK_AVAILABLE = True
except Exception:
    VOSK_AVAILABLE = False

# Offline translation
from transformers import MarianMTModel, MarianTokenizer
MODEL_NAME = "Helsinki-NLP/opus-mt-en-hi"
tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
mt_model = MarianMTModel.from_pretrained(MODEL_NAME)

# Offline TTS
import pyttsx3

# ---------------- CONFIG ----------------
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"wav", "mp3", "ogg", "webm", "m4a"}
VOSK_MODEL_PATH = "models/vosk-model"   # <-- set this to your Vosk model folder
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load Vosk
vosk_model = None
if VOSK_AVAILABLE and os.path.isdir(VOSK_MODEL_PATH):
    print("Loading Vosk model from", VOSK_MODEL_PATH)
    vosk_model = Model(VOSK_MODEL_PATH)
else:
    print("Vosk not available or model path missing.")

# ---------------- HELPERS ----------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def save_uploaded_file(file_storage):
    original_filename = secure_filename(file_storage.filename) if hasattr(file_storage, "filename") else "recording"
    uid = uuid.uuid4().hex
    ext = original_filename.rsplit(".", 1)[1].lower() if "." in original_filename else "webm"
    saved_name = f"{uid}.{ext}"
    saved_path = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
    file_storage.save(saved_path)
    return saved_path

def convert_to_wav_16k_mono(src_path):
    sound = AudioSegment.from_file(src_path)
    sound = sound.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    out_path = src_path.rsplit(".", 1)[0] + "_16k_mono.wav"
    sound.export(out_path, format="wav")
    return out_path

def transcribe_with_vosk(wav_path):
    if vosk_model is None:
        return ""
    wf = wave.open(wav_path, "rb")
    sample_rate = wf.getframerate()
    rec = KaldiRecognizer(vosk_model, sample_rate)
    rec.SetWords(True)
    texts = []
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            res = json.loads(rec.Result())
            if "text" in res:
                texts.append(res["text"])
    final = json.loads(rec.FinalResult())
    if "text" in final:
        texts.append(final["text"])
    return " ".join([t for t in texts if t])

def translate_en_to_hi(text):
    if not text:
        return ""
    batch = tokenizer.prepare_seq2seq_batch([text], return_tensors="pt")
    gen = mt_model.generate(**batch)
    translated = tokenizer.decode(gen[0], skip_special_tokens=True)
    return translated

def generate_tts_hindi(text, output_path):
    if not text:
        return ""
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    voices = engine.getProperty('voices')
    # Try to pick Hindi voice, fallback to default
    hindi_voice = None
    for v in voices:
        if 'hi' in v.id.lower() or 'hindi' in v.name.lower():
            hindi_voice = v.id
            break
    if hindi_voice:
        engine.setProperty('voice', hindi_voice)
    else:
        engine.setProperty('voice', voices[0].id)
    engine.save_to_file(text, output_path)
    engine.runAndWait()
    # Return URL for browser
    return f"/uploads/{os.path.basename(output_path)}"

def extract_features(wav_path):
    y, sr = librosa.load(wav_path, sr=16000, mono=True)
    duration = librosa.get_duration(y=y, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return {
        "duration_s": float(duration),
        "sample_rate": int(sr),
        "mfcc_shape": mfcc.shape
    }

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "no file part"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "no selected file"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "file type not allowed"}), 400

    stt_choice = request.form.get("stt")
    tts_choice = request.form.get("tts")

    saved_path = save_uploaded_file(file)
    wav_path = convert_to_wav_16k_mono(saved_path)

    # 1. Transcription
    transcript = ""
    if stt_choice.startswith("vosk"):
        transcript = transcribe_with_vosk(wav_path)
    elif stt_choice == "whisper-base":
        transcript = "[Whisper-base STT not implemented]"
    elif stt_choice == "deepspeech":
        transcript = "[DeepSpeech STT not implemented]"

    # 2. Translation English -> Hindi
    translated_text = translate_en_to_hi(transcript) if transcript else ""

    # 3. Hindi TTS
    tts_filename = f"{uuid.uuid4().hex}_hindi.wav"
    tts_path = os.path.join(app.config["UPLOAD_FOLDER"], tts_filename)
    tts_output = generate_tts_hindi(translated_text, tts_path)

    # 4. Features
    features = extract_features(wav_path)

    response = {
        "stt_model": stt_choice,
        "tts_model": tts_choice,
        "transcript": transcript,
        "translation": translated_text,
        "tts_output": tts_output,
        "features": features,
        "saved_paths": {
            "original": f"/uploads/{os.path.basename(saved_path)}",
            "wav_16k": f"/uploads/{os.path.basename(wav_path)}"
        }
    }
    return jsonify(response)

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename, as_attachment=False)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
