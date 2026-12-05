# Who Is Speaking? Speaker Identification Using Machine Learning (VoxCeleb1)

**Machine Learning — Fall 2026 Final Project**  
Shajeel Rehman | MS Biomedical Informatics | NYU Grossman School of Medicine

> This project compares classical machine learning models that identify a speaker from a short audio recording using 26 acoustic features extracted with Librosa. The best-performing model, Support Vector Machine (One-vs-One), achieved **79.5% test accuracy**.

## 1. Research Question

Can machine learning identify **who is speaking** in a short audio clip using the characteristics of their voice?

This is a **closed-set, 50-class speaker identification** problem. The model predicts which of 50 known speakers produced an audio recording. It identifies the speaker, not the words being spoken.

## 2. Data

- **Original source:** VoxCeleb1, Visual Geometry Group (VGG), University of Oxford.
- **Official dataset:** https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html
- **Dataset access:** https://www.robots.ox.ac.uk/~vgg/data/voxceleb/
- **Original publication:** Nagrani, Chung and Zisserman (2017), *VoxCeleb: A Large-Scale Speaker Identification Dataset*.
- **Full dataset:** Approximately 153,000 speech recordings from 1,251 celebrities, collected from online videos.
- **Project dataset:** A subset of 50 speakers selected from a VoxCeleb1 mirror, with 60 recordings per speaker.
- **Labels:** Speaker identity; gender metadata was used to balance the selected cohort.
- **Mean audio duration:** Approximately 7.87 seconds.

| Dataset characteristic | Count |
| --- | ---: |
| Speakers | 50 |
| Male speakers | 25 |
| Female speakers | 25 |
| Recordings per speaker | 60 |
| Total audio clips | 3,000 |
| Training clips (80%) | 2,400 |
| Testing clips (20%) | 600 |
| Acoustic features per clip | 26 |

Each speaker contributes 48 training recordings and 12 test recordings, ensuring equal representation across the 50 classes.

## 3. Methodology

1. **Dataset preparation:** Select 50 speakers, balance the speaker groups, organize audio recordings and associate each clip with its speaker label.
2. **Exploratory data analysis (EDA):** Examine speaker counts, gender distribution, clip duration and training/test distribution.
3. **Train–test split:** Allocate 80% of recordings to training and 20% to testing, with all 50 speaker identities represented in both sets.
4. **Audio feature extraction:** Use Librosa to convert raw waveforms into 13 Mel-Frequency Cepstral Coefficients (MFCCs) per time frame.
5. **Feature aggregation:** Compute the mean and standard deviation of each coefficient over time, producing 26 numerical features per audio clip.
6. **Principal Component Analysis (PCA):** Explore the acoustic feature space and visualize how speaker recordings cluster in a lower-dimensional representation.
7. **Machine learning:** Compare Decision Tree, Random Forest, SVM One-vs-Rest and SVM One-vs-One.
8. **Evaluation:** Compare held-out test accuracy, macro F1-score, confusion matrices and per-speaker recall.
9. **Error analysis:** Examine misclassified recordings and identify differences in performance across speaker identities.

### Audio feature extraction parameters

| Parameter | Value |
| --- | --- |
| Sampling rate | 16,000 Hz |
| FFT window size | 1,024 samples (64 ms) |
| Hop length | 256 samples (16 ms) |
| MFCC coefficients | 13 |
| Mean features | 13 |
| Standard deviation features | 13 |
| Total features | 26 |

### Processing pipeline

Audio waveform → STFT → Mel filter bank → Log-Mel energies → DCT → 13 MFCCs → Mean and standard deviation → 26 features → Machine learning → Predicted speaker.

### Models compared

| Model | Rationale |
| --- | --- |
| Decision Tree | Learns interpretable feature-based decision rules. |
| Random Forest | Combines multiple trees to improve robustness. |
| SVM One-vs-Rest | Learns one classifier per speaker against all other speakers. |
| SVM One-vs-One | Compares pairs of speakers using 1,225 pairwise classifiers for 50 classes. |

## 4. Results

The final reported test results identify SVM One-vs-One as the best-performing approach.

| Evaluation metric | Result |
| --- | ---: |
| Best model | SVM One-vs-One |
| Test accuracy | **79.5%** |
| Correct predictions | 477 / 600 |
| Incorrect predictions | 123 / 600 |
| Error rate | 20.5% |
| Uniform random-guess baseline | 2.0% |

### Main findings

- MFCC features contain useful information for distinguishing known speakers.
- SVM One-vs-One achieved the highest reported accuracy among the four evaluated approaches.
- The model correctly identified nearly four out of five test recordings.
- Confusion matrices and per-speaker recall help reveal performance differences that overall accuracy alone cannot show.

## 5. Limitations and Future Work

- The analysis uses only 50 speakers from the larger VoxCeleb1 dataset.
- This is closed-set identification, not recognition of previously unseen speakers or verification of a claimed identity.
- Background noise, recording equipment, speaking style and overlapping speech can affect predictions.
- Averaging MFCCs removes temporal information that may be valuable for recognition.
- A recording-level split may allow clips from the same source video to occur in both sets unless video-level separation is enforced. Future evaluation should use a source-video-disjoint split.
- Future work could compare deep speaker embeddings, such as x-vectors or ECAPA-TDNN, and evaluate generalization on an independent cohort.
- This is an academic experiment, not a validated biometric authentication system.

## 6. Getting the Data

1. Visit the [official VoxCeleb website](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/).
2. Follow the dataset provider's audio access instructions and usage conditions.
3. Obtain VoxCeleb1 and reproduce the 50-speaker subset using the project notebook and selection metadata.
4. Keep the audio files in a local project directory and update the notebook's `DATA_DIR` to match your own computer.

The full VoxCeleb1 audio dataset should not be uploaded to GitHub. Follow the dataset provider's access and redistribution terms. To reproduce the exact experiment, include the original speaker IDs and recording-level train/test manifests with the repository where permitted.

## 7. How to Run

Create a Python virtual environment and install the main dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas librosa scikit-learn matplotlib seaborn tqdm jupyter
jupyter notebook
```

1. Open the final VoxCeleb project notebook.
2. Update the dataset path to point to the local audio directory.
3. Run the data preparation, EDA and train/test split cells.
4. Extract the 26 MFCC features and generate PCA visualizations.
5. Run the model training, testing and error analysis cells.

## 8. Recommended Repository Contents

| File or folder | Description |
| --- | --- |
| `README.md` | Project overview, methodology, results and data source |
| Final Jupyter notebook (`.ipynb`) | Complete analysis and machine learning implementation |
| `requirements.txt` | Python dependencies and tested package versions |
| `VoxCeleb_50_Speakers/MFCC_Results/` | Extracted feature outputs, subject to dataset terms |
| `manifests/` | Selected speaker IDs and exact train/test recording lists |
| `figures/` | EDA, PCA, model comparisons and confusion matrices |
| Final presentation (`.pptx` or `.pdf`) | Research presentation and conclusions |

## 9. References

- Nagrani, A., Chung, J. S., & Zisserman, A. (2017). *VoxCeleb: A Large-Scale Speaker Identification Dataset*. INTERSPEECH. https://www.robots.ox.ac.uk/~vgg/publications/2017/Nagrani17/
- University of Oxford, Visual Geometry Group. [VoxCeleb1 dataset](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html).
- [Librosa](https://librosa.org/) — Audio processing and MFCC extraction.
- [scikit-learn](https://scikit-learn.org/) — PCA, classification and evaluation.
- [NumPy](https://numpy.org/) · [pandas](https://pandas.pydata.org/) · [Matplotlib](https://matplotlib.org/) · [Seaborn](https://seaborn.pydata.org/).
