


import sounddevice as sd
from scipy.io.wavfile import write
import mlx_whisper
from opencc import OpenCC
import os

# Recording settings
duration = 5
sample_rate = 44100

# Traditional Chinese (Taiwan) converter
converter = OpenCC("s2twp")

latest_text = ""

print("=" * 40)
print("       MANDARIN DICTATION DEVICE")
print("=" * 40)
print()
print("Press R + Enter to start recording.")
print("Press Q + Enter to quit.")
print()

try:
    while True:
        command = input("> ").strip().lower()

        if command == "q":
            print("Dictation stopped. Goodbye!")
            break

        elif command == "r":
            print("\nSpeak now!")

            audio = sd.rec(
                int(duration * sample_rate),
                samplerate=sample_rate,
                channels=1
            )
            sd.wait()

            # Save latest recording
            write("test_recording.wav", sample_rate, audio)

            print("Transcribing...")

            result = mlx_whisper.transcribe(
                "test_recording.wav",
                path_or_hf_repo="mlx-community/whisper-small-mlx",
                language="Chinese"
            )

            latest_text = converter.convert(result["text"])

            # Display latest transcription
            os.system("clear")
            print("=" * 40)
            print("       MANDARIN DICTATION DEVICE")
            print("=" * 40)
            print()
            print("LATEST TRANSCRIPTION:")
            print()
            print(latest_text)
            print()
            print("=" * 40)
            print("Press R + Enter to record again.")
            print("Press Q + Enter to quit.")
            print()

        else:
            print("Please enter R to record or Q to quit.")

except KeyboardInterrupt:
    print("\nDictation stopped. Goodbye!")
