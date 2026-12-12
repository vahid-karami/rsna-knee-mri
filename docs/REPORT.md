# Project report: finding knee problems on MRI with almost no labels

*Vahid Karami, December 2026*

## In short

I built a full pipeline for the RSNA Knee Abnormality Detection challenge on Kaggle.
The goal is to look at a knee MRI and say how likely each of 12 findings is: torn ligaments,
torn menisci, arthritis in three parts of the joint, fluid, synovitis, Baker's cyst, bone bruise and fracture.

The hard part is not the model. It is the labels. There are about 4,400 MRI studies, but only
58 of them were labelled by experts. So the main idea of this project is simple:
**every study already has a radiology report, so let the reports do the labelling.**

The code is finished and comes with tests that run on fake data. I have not yet been able to run the full
training, because my Google Colab sessions kept dropping before the long steps were done.
This report explains how the system works, why I made each choice, and what is left to do.
I have not put any made-up numbers in it.

## 1. The data

| What | Roughly how much |
|---|---|
| MRI studies (one knee exam each) | 4,400 |
| Image series | 24,000 |
| DICOM slices | 800,000 (about 250 GB) |
| Hospitals | 19 |
| Studies with expert labels | **58** |
| Report languages | about 9 |

Each study has several series: sagittal, coronal and axial views, with different MRI settings.
The reports are free text, written by different radiologists in English, German, Dutch, Spanish,
French, Italian, Portuguese, Turkish and Greek.

With 58 labelled cases you cannot train a deep image model. You can, however, use them to
*check* other ways of labelling. That is how they are used here.

## 2. How the pipeline works

```
reports ──► rule-based labeller ──┐
        └─► LLM labeller ─────────┼──► compare with 58 expert cases ──► best labels for ~4,350 studies
                                  │
DICOM ──► pick 3 series ──► clean + resize ──► 2.5D CNN ──► 12 probabilities
```

### 2.1 Labelling the reports with rules

File: [`src/knee/report_rules.py`](../src/knee/report_rules.py)

This is a hand-written labeller built from keyword lists for each language. For every finding it asks:

- **Is it mentioned?** For example "tear", "Riss", "scheur", "desgarro", "yırtık", "ρήξη".
- **Is it denied?** "No effusion", "kein Erguss", "geen vocht" count as absent, not present.
- **Is it uncertain?** "Possible tear" or "cannot be excluded" gets 0.5 instead of 1.
- **Which side?** A medial meniscus tear and a lateral one are different labels, so the sentence has to say which.
- **Where is it written?** The *Impression* section counts more, because that is where the radiologist gives the final answer.

Accents and special characters are removed before matching, so the word lists do not need
every spelling. One small bug I found along the way: some Greek reports use the "micro" sign
(µ) instead of the Greek letter mu (μ). They look the same but are different characters,
so the matching failed until I normalised them.

The good thing about rules is that you can read them and see why a report got a label.
The weak point is that they only know the words I wrote down.

### 2.2 Labelling the reports with an LLM

File: [`src/knee/report_llm.py`](../src/knee/report_llm.py)

The second labeller is a small open model (Qwen2.5-3B or 7B Instruct). It gets the report and a
short definition of each finding, and must answer with JSON: 1 for present, 0 for absent,
0.5 for uncertain. It is small enough to run on a free Colab T4 GPU.

Answers are saved line by line, so if Colab disconnects, the run continues from where it stopped.
If the model returns broken JSON for a report, the rule-based score is used for that report instead.

### 2.3 Choosing the labels

File: [`src/knee/build_labels.py`](../src/knee/build_labels.py)

Three label sources are compared on the 58 expert cases: rules, LLM, and the average of the two.
The one with the best macro ROC-AUC against the experts is used to train the image model.
The labels are *soft* (values like 0.5 are kept) so the model learns that some reports are unsure.

### 2.4 Preparing the images

File: [`src/knee/preprocess.py`](../src/knee/preprocess.py)

250 GB does not fit on Colab, so this step runs once inside a Kaggle notebook where the data is
already mounted ([`notebooks/kaggle_preprocess.ipynb`](../notebooks/kaggle_preprocess.ipynb)).
For each study it:

1. picks one fluid-sensitive series in each plane (sagittal, coronal, axial),
2. sorts the slices by their real position in 3D, not by file name,
3. flips the grey scale for images stored as MONOCHROME1,
4. clips brightness to the 1st–99th percentile of that series,
5. resizes to 24 slices of 256 × 256 pixels and saves it as a small `.npz` file.

1,500 studies become about 4 GB, which Colab can download.

### 2.5 The image model

File: [`src/knee/model.py`](../src/knee/model.py)

I used a "2.5D" model. Full 3D CNNs are heavy and there is no big pretrained 3D model for knee MRI,
so instead:

- each slice is stacked with the slice before and after it, making a 3-channel image,
- an ImageNet-pretrained EfficientNet-B0 turns each of those into a feature vector
  (the same network for all slices and all views),
- **attention pooling** learns which slices matter most in each view, and combines them,
- the three views are joined, and a linear layer gives 12 outputs.

If a study has no axial series, for example, that view is masked out instead of filled with noise.

### 2.6 Training

File: [`src/knee/train_image.py`](../src/knee/train_image.py)

- Loss: binary cross-entropy on soft labels
- Optimiser: AdamW with a one-cycle learning rate, mixed precision, gradient accumulation
- Augmentation: random slice subsets, random crops, small brightness and contrast changes
- **No horizontal flips.** Flipping a knee image can swap the medial and lateral side,
  which would quietly turn a medial meniscus tear into a lateral one.

### 2.7 Keeping the evaluation honest

This is the part I care about most. The 58 expert cases are **never** used for training and
**never** used to pick the best epoch. The best epoch is chosen on 15% of the report-labelled
studies that are held aside. Only after that, the expert cases are scored once.
That way the final number is not tuned on the test set, even by accident.

The metric is the one the competition uses: ROC-AUC for each of the 12 findings, averaged (macro ROC-AUC).

## 3. Tests

The real data needs a GPU and a lot of disk, so the repository also has two tests that run
without it:

- [`tests/test_report_rules.py`](../tests/test_report_rules.py): unit tests for the rule-based
  labeller in several languages, covering negation, uncertainty and medial vs lateral.
- [`tests/smoke_test.py`](../tests/smoke_test.py): builds fake DICOM files and runs the whole
  pipeline on CPU (labels → preprocessing → training → prediction) to make sure every step
  connects to the next one.

## 4. Results

**Not available yet.** The full run needs several hours of GPU time for the LLM labelling and
training, and my Colab sessions kept resetting before it finished. I added a save-and-restore
step to the notebook for this reason, but I have not completed a full run with it.

When the run is done, the numbers come from two files and go into this table:

| Stage | Where the number comes from | Macro ROC-AUC on 58 expert cases |
|---|---|---|
| Report labels: rules | `work/labels/label_agreement.csv` | not run yet |
| Report labels: LLM | `work/labels/label_agreement.csv` | not run yet |
| Report labels: average | `work/labels/label_agreement.csv` | not run yet |
| Image model (EfficientNet-B0, 1,500 studies) | `work/models/results.json` | not run yet |

What I expect, and want to check:

- the report labellers should agree with the experts much better than the image model, since the
  report is basically the radiologist's answer written down,
- findings with clear words (ACL tear, effusion, fracture) should be easier than vague ones
  (synovitis, early arthritis),
- some findings have very few positive cases among the 58, so their score will jump around a lot.

## 5. Limitations

- **58 cases is a small test set.** One or two cases can move a single finding's AUC a lot.
- **Report labels are not ground truth.** They record what the radiologist wrote. Sometimes
  a finding is real but not mentioned, or mentioned but not clear on the images.
- **Only 1,500 of 4,400 studies** are used for the image model, to stay within free Colab limits.
- **One series per view.** The other series (T1, non-fat-saturated, etc.) are not used yet.
- This is a portfolio and learning project, not a medical device.

## 6. What I would do next

1. Finish one full run on Kaggle instead of Colab (longer sessions, data already there) and fill in the results.
2. Train on all studies, not only 1,500.
3. Try a larger LLM or a few example reports in the prompt, and compare per language.
4. Add more series per study, and train a few models with different seeds to average them.
5. Look at the cases where the model and the reports disagree. These are often the most interesting ones.

## 7. What I learned

- With few labels, the smartest move is often to find a cheaper source of labels and then measure how good it is.
- A small set of expert labels is more useful as an honest test set than as training data.
- Simple, readable rules are still a strong baseline next to an LLM, and they make the LLM's mistakes easier to spot.
- Medical images have traps that normal images do not, like the left/right flip problem and DICOM slice order.
- Plan for the compute you actually have. A good part of this project was making it fit on free tools.

## Data and licence

Data: RSNA and the contributing hospitals, via Kaggle. The data follows the competition rules and
is not included in this repository. Code: MIT licence.
