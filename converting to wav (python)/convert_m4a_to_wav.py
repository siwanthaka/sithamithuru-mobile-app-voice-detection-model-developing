from pydub import AudioSegment
import os

input_folder = "m4a files"
output_folder = "wav files"

os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if file.endswith(".m4a"):
        m4a_path = os.path.join(input_folder, file)
        wav_path = os.path.join(output_folder, file.replace(".m4a", ".wav"))

        audio = AudioSegment.from_file(m4a_path, format="m4a")
        audio = audio.set_frame_rate(16000).set_channels(1)
        audio.export(wav_path, format="wav")

print("All files converted to WAV successfully.")