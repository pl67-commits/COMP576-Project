# FMA Hip-Hop Dataset and Preprocessed Features

## Overview

This directory contains the audio preprocessing pipeline and extracted audio features for the [COMP576 song recommendation project](https://github.com/pl67-commits/COMP576-Project).

The preprocessing workflow uses the [Free Music Archive (FMA)](https://github.com/mdeff/fma) Small dataset and selects the Hip-Hop genre for analysis.

The processed features are intended for use as input to the Beat and Flow CNN models.

## Dataset

- Dataset: Free Music Archive (FMA)
- Subset: FMA Small
- Genre: Hip-Hop
- Approximate number of selected tracks: 1,000
- Audio format: MP3
- Audio duration: Approximately 30 seconds per track

Refer to the original FMA dataset documentation for dataset information, metadata definitions, and usage terms.

## Preprocessing Pipeline

The audio preprocessing pipeline consists of the following stages:

1. Filter the [FMA metadata](https://os.unil.cloud.switch.ch/fma/fma_metadata.zip) to get the Hip-Hop tracks in the [fma_small subset.](https://os.unil.cloud.switch.ch/fma/fma_small.zip).
2. Locate and download the corresponding audio files.
3. Separate the audio into vocals, drums, bass, and other stems using Demucs.
4. Extract drum and vocal features using Librosa.
5. Align the features to a beat-relative grid with four positions per beat interval.
6. Save the extracted features as compressed NumPy `.npz` files.

## Extracted Features

### Drum Features

Three frequency-band onset features are extracted from the Demucs drum stem.

| Feature | Frequency range |
|---|---|
| Low-frequency onset | 20–150 Hz |
| Mid-frequency onset | 150–2,000 Hz |
| High-frequency onset | 2,000–8,000 Hz |

The onset features represent positive changes in average STFT magnitude within each frequency band.

### Vocal Features

Two features are extracted from the Demucs vocal stem:

| Feature | Description |
|---|---|
| Vocal onset strength | Measures changes in vocal spectral activity |
| Vocal RMS energy | Measures the amplitude energy of the vocal signal |

## Beat Alignment

The features are aligned to a beat-relative grid.

Each beat interval is represented by four equally spaced positions:

- Beat start
- One-quarter of the interval
- One-half of the interval
- Three-quarters of the interval

The features are interpolated from their original audio-frame times onto this grid.

## Feature File Format

Each processed track is saved as a compressed NumPy `.npz` file.

Example filename:

`000002.npz`

The file contains:

| Key | Description |
|---|---|
| `track_id` | FMA track ID |
| `tempo_bpm` | Estimated tempo in beats per minute |
| `beat_times` | Detected beat times in seconds |
| `drum_features` | Beat-aligned drum feature array |
| `vocal_features` | Beat-aligned vocal feature array |

Expected array shapes:

- Drum features: `(number_of_beat_intervals, 4, 3)`
- Vocal features: `(number_of_beat_intervals, 4, 2)`

The number of beat intervals varies between tracks.

## Loading the Features

```python
import numpy as np

def load_track_features(track_id):
    feature_path = (
        FEATURES_DIR
        / f"{int(track_id):06d}.npz"
    )

    with np.load(feature_path) as features:
        return {
            "track_id": int(features["track_id"]),
            "tempo_bpm": float(features["tempo_bpm"]),
            "beat_times": features["beat_times"],
            "drum_features": features["drum_features"],
            "vocal_features": features["vocal_features"]
        }
```

The extracted features can be loaded directly into the model training pipeline **without** rerunning Demucs or Librosa.

## Data Storage

Original MP3 files and separated WAV stems are not included in this repository because they require substantial storage.

The preprocessed `.npz` files are shared through the team's google drive, which is what will be uploaded into the model for training.

## Reproducing the Pipeline

To reproduce the preprocessing workflow:

1. Install the required Python packages listed in `requirements.txt`.
2. Download the [FMA metadata](https://os.unil.cloud.switch.ch/fma/fma_metadata.zip).
3. Configure the dataset and output paths in the notebook.
4. Run the preprocessing notebook.

The Demucs separation stage is computationally expensive. Reuse the provided feature files whenever possible.


## Verification and Validation

The cells near the bottom confirm that 1.) every track was processed succesfully and 2.) the feature extracted using Librosa are in proper shape.

## Notes

The extracted features are numerical representations of audio characteristics and do not contain the original audio recordings.