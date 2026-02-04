# Import necessary libraries
import numpy as np
import librosa
import matplotlib.pyplot as plt
import soundfile as sf

# load an example from the training set
train_folder = './dcase2024t5_dataset/Development_set/Development_Set/Training_Set'
audio_path = f'{train_folder}/BV/2015-09-04_08-04-59_unit03.wav'
label_path = f'{train_folder}/BV/2015-09-04_08-04-59_unit03.csv'
audio, sr = sf.read(audio_path)
print(f'Audio shape: {audio.shape}, Sample rate: {sr}')

# visualize audio waveform over time: A(t) and spectrogram S(t, f)
plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(np.linspace(0, len(audio) / sr, num=len(audio)), audio)
plt.title('Audio Waveform')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.subplot(2, 1, 2)
D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
plt.colorbar(format='%+2.0f dB')
plt.title('Spectrogram')
plt.tight_layout()
plt.show()