import librosa
import numpy as np
import soundfile as sf
import os
import random
from scipy.signal import butter, lfilter

input_folder = "wav_files"
output_folder = "augmented"

os.makedirs(output_folder, exist_ok=True)

target_samples = 1000
count = 0

files = [f for f in os.listdir(input_folder) if f.endswith(".wav")]

# --------------------
# Augmentation functions
# --------------------

def add_noise(data):
    noise = np.random.randn(len(data))
    return data + 0.003 * noise


def change_volume(data):
    factor = random.uniform(0.7, 1.3)
    return data * factor


def change_speed(data):
    rate = random.uniform(0.9, 1.1)
    return librosa.effects.time_stretch(data, rate=rate)


def change_pitch(data, sr):
    steps = random.randint(-2, 2)
    return librosa.effects.pitch_shift(data, sr=sr, n_steps=steps)


def add_echo(data):
    echo_strength = random.uniform(0.2, 0.4)
    delay = random.randint(2000, 4000)

    echo = np.zeros(len(data) + delay)
    echo[:len(data)] = data
    echo[delay:] += echo_strength * data

    return echo[:len(data)]


def add_reverb(data):
    impulse = np.random.randn(1500) * 0.01
    return np.convolve(data, impulse, mode="same")


def telephone_effect(data, sr):
    low = 300
    high = 3400
    b, a = butter(4, [low/(sr/2), high/(sr/2)], btype="band")
    return lfilter(b, a, data)


# --------------------
# Generate samples
# --------------------

while count < target_samples:

    file = random.choice(files)

    path = os.path.join(input_folder, file)

    audio, sr = librosa.load(path, sr=16000)

    aug = audio.copy()

    if random.random() < 0.5:
        aug = add_noise(aug)

    if random.random() < 0.5:
        aug = change_volume(aug)

    if random.random() < 0.5:
        aug = change_speed(aug)

    if random.random() < 0.5:
        aug = change_pitch(aug, sr)

    if random.random() < 0.4:
        aug = add_echo(aug)

    if random.random() < 0.3:
        aug = add_reverb(aug)

    if random.random() < 0.3:
        aug = telephone_effect(aug, sr)

    aug = aug / np.max(np.abs(aug))

    out_file = os.path.join(output_folder, f"aug_{count}.wav")

    sf.write(out_file, aug, sr)

    count += 1

print("Generated samples:", count)