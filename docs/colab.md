# Heavy work on Google Colab: weeks 9 to 18

Training fills the memory of the PC, so it runs on Colab. The PC is only for editing and small tests. There are two notebooks:

- **[Weeks 9 to 18](https://colab.research.google.com/github/bachcodingg/Driving-plate-recognizer/blob/main/notebooks/colab_weeks_9_to_18.ipynb): use this one.** Choose the week, then **Run all**.
- [Single jobs](https://colab.research.google.com/github/bachcodingg/Driving-plate-recognizer/blob/main/notebooks/colab_training.ipynb): the setup check, and every job on its own.

## Set up once (about 10 minutes)

1. On the PC, open the folder `build/colab_upload`. It holds one folder, `plate-recognizer` (29 MB).
2. Open [Google Drive](https://drive.google.com) and drag the folder `plate-recognizer` into **My Drive**. Do not share it: `private/` names real cars.
3. Open the notebook **Single jobs** (link above).
4. **Runtime > Change runtime type > T4 GPU**.
5. Leave the job on `check` and choose **Runtime > Run all**. Allow access to Drive.

At the end `check` says "Setup works" and how many hours the reader training takes on that machine. First result on free Colab, 2027-01-01: about 0.7 seconds per step, so about 3 hours for `reader-de` and 45 minutes for `finetune-de`, plus downloads and measuring.

## Single jobs

Choose the job, give a new training a new `RUN_NAME`, then **Run all**. If Colab disconnects, run it again with the **same** settings: training continues from its last save, at most 1,000 steps back.

| Job | What it does | GPU |
|---|---|---|
| `check` | Tests the setup and estimates the training time | yes |
| `china` | Proves that Chinese reads did not change. Downloads the Chinese photos first | no |
| `detector` | Trains the plate detector. Downloads all photos first | yes |
| `reader-de` | Trains the German reader on drawn plates | yes |
| `finetune-de` | Trains the German reader further with real plates of the group `train`, then measures it | yes |
| `measure-de` | Measures the current German models, or those of `OTHER_RUN`, on the development plates | no |
| `find-de` | Finds plates that may be German, for the labelling form | yes |
| `labels-de` | Adds the answers of the form to `labels.csv` | no |
| `threshold-de` | Builds the German release and sets its confidence limit, if enough plates support one | no |
| `final-de` | The one final German measurement on the group `final`. Works once, and only with a limit | no |
| `reader-vn` | Trains the Vietnamese reader on drawn car plates | yes |
| `keep` | Uses the model of `OTHER_RUN` from now on. The old one stays on Drive as a backup | no |

A finished training never replaces a model by itself. Compare first (`measure-de`), then `keep`.

## The ten weeks

| Week | Colab does | You do |
|---|---|---|
| 9 | Checks all 7,600 Chinese reads against the release | Send the result |
| 10 | Finds up to 1,000 plates that may be German | In the form: click the German ones, then type them |
| 11 | Nothing new | Finish the form, also the 199 old labels to check |
| 12 | Adds your labels, trains the detector, measures before and after | Decide: `USE_NEW_MODEL` |
| 13 | Trains the reader with your plates, measures before and after | Decide: `USE_NEW_MODEL` |
| 14 | Checks China again, builds the release, sets the confidence limit | If there is a limit: `FINAL_TEST`, once |
| 15 | Nothing | Find a site for the trial |
| 16 | Nothing: official Vietnamese sizes and a search for photos, on the PC | Agree to downloads |
| 17 | Trains the Vietnamese reader, cars only | Only after week 16 |
| 18 | **Not ready.** Measuring needs the photos of week 16 | |

Weeks are the estimates of the [expansion plan](expansion_plan.md). A week can be started again at any time; finished trainings are not repeated.

## Labelling

- Every answer is on Drive at once. Close the tab whenever you like and run the week again to go on.
- The form does not show what the reader thinks, so that it cannot influence you.
- In a trial on 694 photos, roughly one in ten pictures was German. Most of step 1 is looking and clicking on.
- New plates from photos the detector is trained on are used for training only. The others go to `dev` or `final`. A car is never in two groups.
- Your answers also correct the old labels, including those of the test. `private/label_queue/labels_before.csv` keeps the old file.

**The confidence limit will probably not come from these photos.** The release rule needs at least 381 automatic decisions without a mistake on `dev`, and about as many again on `final`. The open photos hold perhaps 60 more German plates that may be used for measuring. Week 14 then says so, sets no limit and leaves the final plates unused. Several hundred photos from a real site would solve it.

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
