# One More Time: Recommending Songs by Beat and Flow


## Abstract

Music recommenders on streaming platforms rely mostly on listening history, which favors already-popular tracks and cannot retrieve songs by how they sound rhythmically. We propose a content-based recommender that, given a query song, returns the songs most similar in beat and vocal flow, the rhythmic placement of a vocalist's syllables against the beat. Each track is separated into drum and vocal stems and represented on a beat-relative time grid, and a lightweight dual-branch CNN trained with contrastive learning maps each stem to a Beat or Flow embedding invariant to key, timbre and tempo. Recommendations use audio alone, with no popularity statistics or lyrics. Using the Hip-Hop subset of the Free Music Archive, we evaluate beat-only, flow-only and combined embeddings against hand-crafted-feature and MERT baselines using Precision@K, Recall@K and NDCG@5, and assess the approach's ability to surface long-tail music.

## Introduction

### Problem

Music streaming services such as Spotify and YouTube recommend songs mostly through collaborative filtering: a track is suggested because listeners with similar histories played it, often supplemented by metadata and lyrics. This approach favors music that is already popular, so the long tail of independent artists is rarely surfaced [1]. It also cannot answer a request about how a song actually sounds rhythmically, such as "find me songs with this beat and this kind of flow." Content-based recommenders that learn directly from audio need no listening history [2], but they typically rely on general-purpose audio embeddings such as MERT [3], which compress rhythm, melody, timbre and production style into a single vector. Recent work has started separating musical factors, by instrument [4] and by melody, rhythm and timbre [5], but to our knowledge, none of it models vocal flow: the way a vocalist places syllables, accents and rhymes against the beat, which is central to how listeners experience rap and much of contemporary pop.

Our research question is: *Given a query song, can a deep learning model retrieve the songs most similar to it in beat and vocal flow, using only the audio and independently of popularity and lyrics?*

### Background

A digital recording is a waveform, a sequence of air-pressure samples over time. Audio models typically work instead on a spectrogram, computed by applying a Fourier transform to short overlapping windows of the signal, which shows how energy at each frequency evolves over time. From the spectrogram one can derive an onset-strength signal that spikes whenever a drum is struck or a syllable begins, and beat-tracking algorithms use its periodicities to locate the beat grid [6]. Source-separation networks such as Demucs [7] split a mixed recording into stems (vocals, drums, bass and other instruments) so that each can be analyzed on its own.

Two musical notions define our notion of similarity. The *beat* is the pattern of drum hits within each bar, including micro-timing such as swing. *Flow*, a term from rap, describes how a vocalist positions syllables, accents and rhymes relative to the beat. Music theorists have analyzed it as a rhythmic system in its own right [8], and the MCFlow corpus provides hand transcriptions of rapped verses for corpus study [9]. Both are defined relative to the beat grid, so describing them in beat-relative rather than absolute time makes them comparable across songs at different tempos.

To compare songs, our model computes *embeddings*: vectors produced by a neural network such that similar songs lie close together, so that recommendation reduces to finding the nearest neighbors of the query song. We train the network with *contrastive learning*, which needs no human labels. It pulls together different views of the same excerpt, for example the same verse pitch-shifted, equalized or time-stretched, and pushes apart excerpts from different songs. The chosen transformations determine what the model learns to ignore, here key, timbre and tempo, so that what remains in the embedding is beat and flow.

### Previous Work

Our approach is motivated by existing research in music information retrieval (MIR), music representation learning, and disentangled representation learning. Li et al. 2023 introduced MERT, a pretrained music-audio representation model designed to capture general musical information from audio recordings [3]. MERT uses self-supervised learning and incorporates musical information, including pitch and tonal characteristics, during pretraining. This means that instead of training an audio encoder from scratch, we can use its learned representation and train smaller, factor-specific filters for beat and melody. Another study, Hashizume et al. 2025, investigated how music similarity can be separated into different instrumental parts [4]. We will adapt this general concept of separated representations to rhythmic and melodic characteristics.

### Why Does It Matter?

Popularity-driven recommendation creates a feedback loop: songs that are played get recommended, and songs that are recommended get played, so new independent artists struggle to be discovered regardless of musical merit [1]. A recommender based purely on beat and flow treats a track with ten plays the same as one with ten million, which gives streaming services a discovery feature that surfaces the long tail by how songs sound rather than by who already listens to them. It would also serve users who think in rhythmic terms, such as producers and DJs searching for tracks by groove, or artists looking for reference tracks by vocal delivery.

Deep learning is needed because hand-crafted descriptors such as tempo or syllable rate capture only coarse statistics. Two verses with identical tempo and syllable density can feel completely different depending on where accents and pauses fall, and no simple rule defines when two flows are "similar." Learned embeddings can capture these higher-order temporal patterns, and contrastive training lets the model learn them from unlabeled audio, which is essential because no labeled dataset of beat or flow similarity exists.

## Experiment / Implementation

### Dataset

We will use the Free Music Archive (FMA) dataset introduced by Defferrard et al. (2017) [10], a collection of Creative Commons–licensed tracks. FMA Small contains 8,000 30-second clips balanced across eight genres. Since flow is defined by vocal rhythm, our primary target is its Hip-Hop subset (1,000 tracks).

### Design Requirements

The system should satisfy the following requirements:

- Separate each track into drum and vocal stems.
- Represent both stems on a beat-relative time grid to keep songs with different tempos compatible.
- Learn the Beat embedding from the drum stem, and the Flow embedding from the vocal stem.
- Make both embeddings invariant to key, timbre and tempo.
- Use audio only: no popularity statistics, listening history, or lyrics as inputs.
- Recommend by cosine similarity, with a user-adjustable weighting between beat and flow.

### Initial Architecture and Design

The system uses a dual-branch encoder:

- **Preprocessing:** Demucs [7] separates each clip into stems, and the Librosa beat tracker [11] locates the beat grid.
- **Beat Encoder:** onset-strength envelopes of the drum stem in low, mid and high frequency bands (approximating kick, snare and hi-hat), resampled to a beat-synchronous grid of four frames per beat.
- **Flow Encoder:** onset strength and energy envelope of the vocal stem on the same beat-synchronous grid, capturing where syllables and accents fall. Pitch features are deliberately excluded to keep flow separated from melody.
- **Encoders:** two small 1D CNNs over the beat-synchronous sequences, each followed by pooling and a projection to an L2-normalized 128-dimensional embedding.
- **Training:** contrastive learning (NT-Xent). Positive pairs are two different segments of the same track, each with random augmentations (pitch shift, equalization, time stretch, etc.):

  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{contrastive, beat}} + \mathcal{L}_{\text{contrastive, flow}} + \lambda\,\mathcal{L}_{\text{orthogonality}}$$

  where an orthogonality term discourages redundancy between the two embeddings.
- **Recommendation:**

  $$S(A, B) = \alpha\,S_{\text{beat}}(A, B) + \beta\,S_{\text{flow}}(A, B)$$

  where $\alpha + \beta = 1$ is set by the user, returning the Top-K tracks by score.

### Step-by-Step Implementation

1. **Dataset Preparation:** download FMA Small, select the Hip-Hop subset, and join the metadata. *Success:* all clips load and match their metadata.
2. **Stem Separation and Beat Tracking:** run Demucs [7] for stem separation and the Librosa beat tracker [11] on every clip. *Success:* manually spot-checking 30 clips returns at least 90% clean vocal stems and correctly aligned beat grids.
3. **Feature Extraction:** compute beat-synchronous drum and vocal features. *Success:* time-stretched copies of a clip produce nearly identical features, confirming tempo invariance.
4. **Baselines:** implement two baselines, hand-crafted features (tempo, onset rate, syllable rate, etc.) and pretrained MERT embeddings [3], both with cosine similarity. *Success:* both baselines produce Top-K recommendations for every query.
5. **Model Training:** train both encoders with the combined loss. *Success:* contrastive loss converges.
6. **Recommendation Module:** precompute embeddings for the corpus and implement weighted Top-K retrieval. *Success:* every query returns results in under 3 seconds.
7. **Evaluation:** we define relevance in three ways: tracks by the same artist (Precision@K), other segments of the same track (Recall@K), and listener ratings of the top 5 results by volunteers (NDCG@5). We compare beat-only, flow-only, and combined embeddings against the baselines.

## Limitations

There are two primary challenges we expect to encounter. First, because music is subjective, there is no ground-truth labeled dataset for beat and flow similarity. If needed, we will generate synthetic audio variations and use existing dataset information to evaluate the results. Second, automated beat detection can become inaccurate in songs with complex rhythm or changing tempos, which we can mitigate by adjusting our model's pooling design.

## Potential Impact

The expected contribution of our project is an empirical investigation of a simplified disentangled music representation approach, rather than developing a novel music recommendation system. Beyond recommending songs to listeners, this can potentially assist artists and musicians with copyright analysis by detecting structural copying instead of relying on lyrics.

## References

[1] Ò. Celma, *Music Recommendation and Discovery: The Long Tail, Long Fail, and Long Play in the Digital Music Space*. Berlin, Heidelberg: Springer, 2010.

[2] A. van den Oord, S. Dieleman, and B. Schrauwen, "Deep content-based music recommendation," in *Advances in Neural Information Processing Systems 26 (NIPS 2013)*, 2013, pp. 2643–2651.

[3] Y. Li et al., "MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2024. [Online]. Available: https://arxiv.org/abs/2306.00107

[4] Y. Hashizume, L. Li, A. Miyashita, and T. Toda, "Learning Separated Representations for Instrument-based Music Similarity," arXiv:2503.17281v2, Jul. 2025. [Online]. Available: https://arxiv.org/abs/2503.17281v2

[5] A. Roy, J. Liang, and D. Herremans, "MERIT: Learning Disentangled Music Representations for Audio Similarity," arXiv:2605.27346, May 2026. [Online]. Available: https://arxiv.org/abs/2605.27346

[6] M. Müller, *Fundamentals of Music Processing: Using Python and Jupyter Notebooks*, 2nd ed. Cham: Springer, 2021.

[7] S. Rouard, F. Massa, and A. Défossez, "Hybrid Transformers for Music Source Separation," in *Proc. IEEE Int. Conf. Acoustics, Speech and Signal Processing (ICASSP)*, 2023, pp. 1–5.

[8] K. Adams, "On the Metrical Techniques of Flow in Rap Music," *Music Theory Online*, vol. 15, no. 5, Oct. 2009.

[9] N. Condit-Schultz, "MCFlow: A Digital Corpus of Rap Transcriptions," *Empirical Musicology Review*, vol. 11, no. 2, pp. 124–147, 2016.

[10] M. Defferrard, K. Benzi, P. Vandergheynst, and X. Bresson, "FMA: A Dataset for Music Analysis," in *Proc. 18th Int. Society for Music Information Retrieval Conf. (ISMIR)*, 2017. [Online]. Available: https://arxiv.org/abs/1612.01840

[11] B. McFee, C. Raffel, D. Liang, D. P. W. Ellis, M. McVicar, E. Battenberg, and O. Nieto, "librosa: Audio and music signal analysis in Python," in *Proc. 14th Python in Science Conf. (SciPy)*, 2015, pp. 18–25.