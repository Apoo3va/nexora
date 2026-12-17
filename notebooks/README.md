# Kaggle notebooks

These notebooks run the long jobs on free Kaggle machines: SmolVLA on a GPU (Tesla T4), RL on a CPU.
They clone this repository, so they always run the code on `main`. Each one says at the top which
settings it needs (accelerator, Internet on, and the output of an earlier notebook added as an
input where a trained model is needed). Run them with **Save Version -> Save & Run All**, so they
keep running after the browser closes.

| Notebook | What it does | Time on Kaggle |
|---|---|---|
| `01_train_smolvla.ipynb` | Records 100 scripted demos (seeds 2000-2099), converts them to a LeRobot dataset, fine-tunes `lerobot/smolvla_base` for 4,000 steps and evaluates it | ~6 h |
| `02_evaluate_smolvla.ipynb` | Evaluates a trained model on hard, distractors, lighting, unseen colours and held-out scenes | ~4.5 h |
| `03_diagnose_smolvla.ipynb` | Checks the model's inputs, compares its predictions with a demo, and records a GIF of one attempt | ~15 min |
| `04_train_smolvla_longer.ipynb` | Continues training to 10,000 steps and measures success at 6k, 8k and 10k steps | ~8.5 h |
| `05_train_rl.ipynb` | CPU only: SAC from scratch and demo-guided SAC (3 seeds), 200,000 steps each, in parallel | ~6 h |
| `06_probe_smolvla.ipynb` | Tests whether the 10k SmolVLA uses the instruction (same image, three colour words) and which cube it delivers | ~1 h |

SmolVLA training needs a GPU, which the laptop used for the rest of the project (GTX 1650, 4 GB)
cannot do; the RL runs need several CPU cores for hours. Short versions of both run anywhere.
