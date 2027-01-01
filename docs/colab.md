# Heavy work on Google Colab: weeks 9 to 18

Training fills the memory of the PC, so it runs on Colab. The PC is only for editing and small tests. The notebook is [`notebooks/colab_training.ipynb`](../notebooks/colab_training.ipynb).

## Set up once (about 10 minutes)

1. On the PC, open the folder `build/colab_upload`. It holds one folder, `plate-recognizer` (29 MB).
2. Open [Google Drive](https://drive.google.com) and drag the folder `plate-recognizer` into **My Drive**. Do not share it: `private/` names real cars.
3. Open the [notebook in Colab](https://colab.research.google.com/github/bachcodingg/Driving-plate-recognizer/blob/main/notebooks/colab_training.ipynb).
4. **Runtime > Change runtime type > T4 GPU**.
5. Leave the job on `check` and choose **Runtime > Run all**. Allow access to Drive.

At the end `check` says "Setup works" and how many hours the reader training takes on that machine. First result on free Colab, 2027-01-01: about 0.7 seconds per step, so about 3 hours for `reader-de` and 45 minutes for `finetune-de`, plus downloads and measuring.

## Every time

Choose the job, give a new training a new `RUN_NAME`, then **Run all**. If Colab disconnects, run it again with the **same** settings: training continues from its last save, at most 1,000 steps back.

| Job | What it does | GPU |
|---|---|---|
| `check` | Tests the setup and estimates the training time | yes |
| `china` | Proves that Chinese reads did not change. Downloads the Chinese photos first | no |
| `detector` | Trains the plate detector. Downloads all photos first | yes |
| `reader-de` | Trains the German reader on drawn plates | yes |
| `finetune-de` | Trains the German reader further with real plates of the group `train`, then measures it | yes |
| `measure-de` | Measures the current German models, or those of `OTHER_RUN`, on the development plates | no |
| `final-de` | The one final German measurement on the group `final`. Works once | no |
| `reader-vn` | Trains the Vietnamese reader on drawn car plates | yes |
| `keep` | Uses the model of `OTHER_RUN` from now on. The old one stays on Drive as a backup | no |

A finished training never replaces a model by itself. Compare first (`measure-de`), then `keep`.

## The ten weeks

| Week | Work | On Colab | From you |
|---|---|---|---|
| 9 (code done) | Connect the detector and "no plate" to the gate, for Germany only | `check`, then `china` | Set up Drive |
| 10 to 11 | Find harder German plates: dark, dirty, tilted, seasonal. Label them as `train`, `dev` and `final` | none | A person checks the labels |
| 12 | Train the detector again with what week 9 showed | `detector`, `measure-de`, `keep` | |
| 13 | Train the reader with real plates | `finetune-de`, `keep` | |
| 14 | Set the confidence limit on real plates, then measure once | `final-de`, `china` | Agree that nothing changes any more |
| 15 | Reserve; two weeks of shadow mode can start | none | A site |
| 16 | Vietnam: official sizes and letters, search for openly licensed photos | none | Agree to downloads |
| 17 | First Vietnamese reader, cars only | `reader-vn` | |
| 18 | Measure on real Vietnamese plates, if photos were found | to be added | A person checks the labels |

Weeks are the estimates of the [expansion plan](expansion_plan.md).

**Still missing, so do not run these jobs yet:**
- `finetune-de` needs plates in the group `train`, `final-de` those in the group `final`. Both come in weeks 10 and 11, and both jobs stop with a message until then.
- `reader-vn` runs, but the Vietnamese sizes and letters are provisional until week 16.
- The step that sets the confidence limit in week 14 is not written yet.

After new labels: replace `private/labels.csv` on Drive with the new `data/germany/labels.csv` from the PC.

## Good to know

- **Free Colab is not guaranteed.** Google limits how long a session runs and how often you get a GPU, and the limits change ([FAQ](https://research.google.com/colaboratory/faq.html)). The last cell gives the GPU back when a job is finished.
- **Drive space:** a training run needs up to about 80 MB, but replaced saves can also sit in the trash. Empty it now and then.
- **`china` on Colab** allows a difference of 0.001 in the confidence, because another processor rounds differently. Plates and decisions must be identical. If a few differ, repeat the check on the PC before blaming the code.
- **Kaggle as a backup:** the Chinese training ran there ([guide](../scripts/kaggle/README.md)). These new jobs are not set up for Kaggle.

| Message | What to do |
|---|---|
| `No GPU` | Runtime > Change runtime type > T4 GPU. If there is none, try again later |
| `Not in ...: models/...` | The Drive folder is missing files. Upload `plate-recognizer` again |
| `The run ... is finished` | Choose a new `RUN_NAME`, or use `keep` |
| `started with other code` | Only a note. For a clean result start again under a new name |
