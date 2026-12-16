# SmolVLA notebooks (Kaggle)

These notebooks fine-tune and evaluate SmolVLA on a free Kaggle GPU (Tesla T4). They clone this
repository, so they always run the code on `main`. Each one says at the top which settings it needs
(GPU T4 x2, Internet on, and for 02-04 the output of notebook 01 added as an input).

| Notebook | What it does | Time on Kaggle |
|---|---|---|
| `01_train_smolvla.ipynb` | Records 100 scripted demos (seeds 2000-2099), converts them to a LeRobot dataset, fine-tunes `lerobot/smolvla_base` for 4,000 steps and evaluates it | ~6 h |
| `02_evaluate_smolvla.ipynb` | Evaluates a trained model on hard, distractors, lighting, unseen colours and held-out scenes | ~4.5 h |
| `03_diagnose_smolvla.ipynb` | Checks the model's inputs, compares its predictions with a demo, and records a GIF of one attempt | ~15 min |
| `04_train_smolvla_longer.ipynb` | Continues training to 10,000 steps and measures success at 6k, 8k and 10k steps | ~8.5 h |

Training needs a GPU. Nothing here runs on the laptop used for the rest of the project
(GTX 1650, 4 GB).
