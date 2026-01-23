import os
import wave
import time
import pyaudio
import numpy as np
from scipy.io import wavfile
from faster_whisper import WhisperModel

import voice_service as vs
from rag.AIVoiceAssistant import AIVoiceAssistant

DEFAULT_MODEL_SIZE = "medium"
DEFAULT_CHUNK_LENGTH = 5  # 5 seconds is a good balance
SILENCE_THRESHOLD = 800  # Increased to avoid detecting pauses in speech
SILENCE_DURATION = 3.0  # Require 3 seconds of silence before stopping

# Phrases that should be ignored (likely AI echo or noise)
NOISE_PHRASES = [
    "thank you",
    "thanks",
    "thank you very much",
    "hey",
    "hello",
    "hi",
    "okay",
    "ok",
    "yeah",
    "yep",
    "yes",
    "no",
    "mm-hmm",
    "uh-huh"
]

def is_noise_or_echo(text):
    """Check if transcription is likely noise or AI echo."""
    if not text:
        return True
    
    text = text.strip().lower()
    
    # Too short
    if len(text) < 8:
        return True
    
    # Check word count (need at least 2 words for a real question)
    words = text.split()
    if len(words) < 2:
        return True
    
    # Check against noise phrase blacklist
    if text in NOISE_PHRASES:
        return True
    
    return False

ai_assistant = AIVoiceAssistant()


def is_silence(data, max_amplitude_threshold=500):
    """Check if audio data contains silence."""
    max_amplitude = np.max(np.abs(data))
    return max_amplitude <= max_amplitude_threshold


def record_audio_chunk(audio, stream, chunk_length=DEFAULT_CHUNK_LENGTH):
    """Record audio with smart VAD - stops only after extended silence."""
    frames = []
    silent_chunks = 0
    speech_detected = False
    max_chunks = int(16000 / 1024 * chunk_length)
    silence_threshold_chunks = int(16000 / 1024 * SILENCE_DURATION)
    
    for i in range(max_chunks):
        try:
            data = stream.read(1024, exception_on_overflow=False)
            frames.append(data)
            
            # Check if this chunk contains speech
            audio_data = np.frombuffer(data, dtype=np.int16)
            max_amplitude = np.max(np.abs(audio_data))
            
            if max_amplitude > SILENCE_THRESHOLD:
                speech_detected = True
                silent_chunks = 0  # Reset silence counter on any speech
            else:
                # Only count silence if speech was already detected
                if speech_detected:
                    silent_chunks += 1
                    # Only stop if we have EXTENDED silence (2.5+ seconds)
                    if silent_chunks >= silence_threshold_chunks:
                        print(f"[Detected end of speech after {silent_chunks} silent chunks]")
                        break
                        
        except Exception as e:
            print(f"Error reading audio stream: {e}")
            return True  # Treat as silence to continue loop
    
    # If no speech was detected at all, return True (silence)
    if not speech_detected:
        return True

    temp_file_path = 'temp_audio_chunk.wav'
    with wave.open(temp_file_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(audio.get_sample_size(pyaudio.paInt16))
        wf.setframerate(16000)
        wf.writeframes(b''.join(frames))

    # Check if the recorded chunk contains silence
    try:
        samplerate, data = wavfile.read(temp_file_path)
        if is_silence(data):
            os.remove(temp_file_path)
            return True
        else:
            return False
    except Exception as e:
        print(f"Error while reading audio file: {e}")
        return False

    

def transcribe_audio(model, file_path):
    segments, info = model.transcribe(file_path, beam_size=5)  # Reduced from 7 to 5 for speed
    transcription = ' '.join(segment.text for segment in segments)
    return transcription


def main():
    
    model_size = DEFAULT_MODEL_SIZE + ".en"
    model = WhisperModel(model_size, device="cpu", compute_type="int8", num_workers=4)
    
    audio = pyaudio.PyAudio()
    
    # List available audio devices
    print("\n=== Available Audio Devices ===")
    for i in range(audio.get_device_count()):
        info = audio.get_device_info_by_index(i)
        if info['maxInputChannels'] > 0:
            print(f"Device {i}: {info['name']} (Input Channels: {info['maxInputChannels']})")
    print("================================\n")
    
    try:
        stream = audio.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, 
                          frames_per_buffer=1024, input_device_index=None)
    except Exception as e:
        print(f"Error opening audio stream: {e}")
        print("Please check:")
        print("1. Your microphone is connected")
        print("2. Microphone permissions are granted to Python")
        print("3. No other application is using the microphone")
        audio.terminate()
        return
    
    customer_input_transcription = ""

    # Initial greeting from AI
    initial_greeting = "Hey, how can I help you?"
    print("AI Assistant: {}".format(initial_greeting))
    vs.play_text_to_speech(initial_greeting)

    try:
        while True:
            chunk_file = "temp_audio_chunk.wav"
            
            # Record audio chunk
            print("_ [Listening...]")
            is_silent = record_audio_chunk(audio, stream)
            
            if not is_silent:
                # Transcribe audio
                transcription = transcribe_audio(model, chunk_file)
                os.remove(chunk_file)
                
                # Filter out noise, echo, and invalid transcriptions
                if is_noise_or_echo(transcription):
                    print(f"[Filtered noise: {transcription}]")
                    continue
                
                print("Customer:{}".format(transcription))
                
                # Add customer input to transcript
                customer_input_transcription += "Customer: " + transcription + "\n"
                
                # Process customer input and get response from AI assistant
                print("[Processing...]")
                start_time = time.time()
                output = ai_assistant.interact_with_llm(transcription)
                end_time = time.time()
                response_time = end_time - start_time
                
                if output:
                    output = output.lstrip()
                    print(f"⏱️  Response Time: {response_time:.2f} seconds")
                    vs.play_text_to_speech(output)
                    print("AI Assistant:{}".format(output))
                    
                    # Add a brief pause after AI speaks to prevent echo pickup
                    time.sleep(1.5)


    
    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        try:
            if stream.is_active():
                stream.stop_stream()
            stream.close()
        except:
            pass
        audio.terminate()

if __name__ == "__main__":
    main()