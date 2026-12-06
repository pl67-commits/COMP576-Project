import librosa
import numpy as np


def track_beats(drums, sr):
    hop_length = 512
    tempo, beat_frames = librosa.beat.beat_track(
        y=drums, sr=sr, hop_length=hop_length, units="frames")
    tempo_bpm = float(np.asarray(tempo).reshape(-1)[0])
    beat_times = librosa.frames_to_time(
        beat_frames, sr=sr, hop_length=hop_length)
    return tempo_bpm, beat_times


def extract_features(drums, vocals, sr, beat_times):
    n_fft = 2048
    hop_length = 512

    drum_stft = np.abs(librosa.stft(drums, n_fft=n_fft, hop_length=hop_length))
    frequencies = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    bands = [(20, 150), (150, 2000), (2000, 8000)]
    drum_onsets = []
    for low, high in bands:
        mask = (frequencies >= low) & (frequencies < high)
        band_energy = drum_stft[mask].mean(axis=0)
        onset = np.maximum(np.diff(band_energy, prepend=band_energy[0]), 0)
        drum_onsets.append(onset)
    drum_features = np.stack(drum_onsets, axis=-1)

    vocal_onset = librosa.onset.onset_strength(
        y=vocals, sr=sr, hop_length=hop_length)
    vocal_energy = librosa.feature.rms(
        y=vocals, frame_length=n_fft, hop_length=hop_length)[0]
    L = min(len(vocal_onset), len(vocal_energy))
    vocal_onset, vocal_energy = vocal_onset[:L], vocal_energy[:L]
    vocal_features = np.stack([vocal_onset, vocal_energy], axis=-1)

    if len(beat_times) < 2:
        raise ValueError("Not enough beats detected")

    beat_intervals = np.diff(beat_times)
    beat_positions = np.arange(4) / 4
    grid_times = (beat_times[:-1, None]
                  + beat_intervals[:, None] * beat_positions[None, :]).reshape(-1)

    n_frames = min(drum_features.shape[0], vocal_features.shape[0])
    drum_features = drum_features[:n_frames]
    vocal_features = vocal_features[:n_frames]
    frame_times = librosa.frames_to_time(
        np.arange(n_frames), sr=sr, hop_length=hop_length)

    drum_sync = np.stack([
        np.interp(grid_times, frame_times, drum_features[:, i])
        for i in range(3)], axis=-1)
    vocal_sync = np.stack([
        np.interp(grid_times, frame_times, vocal_features[:, i])
        for i in range(2)], axis=-1)

    return drum_sync.reshape(-1, 4, 3), vocal_sync.reshape(-1, 4, 2)
