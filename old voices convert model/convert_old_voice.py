import librosa
import soundfile as sf
import os
import numpy as np

input_folder = "input_wav"
output_folder = "old_voice_wav"

os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if file.endswith(".wav"):
        path = os.path.join(input_folder, file)

        y, sr = librosa.load(path, sr=None)

        # lower pitch (older voice effect)
        y_pitch = librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)

        # slower speech
        y_slow = librosa.effects.time_stretch(y_pitch, rate=0.92)

        # add small noise (older vocal texture)
        noise = np.random.normal(0, 0.002, len(y_slow))
        y_old = y_slow + noise

        out_path = os.path.join(output_folder, file)
        sf.write(out_path, y_old, sr)

print("Finished converting voices.")