# CoffeeGrade: Autonomous Coffee Bean Grading (from zero)

This project follows the course notebooks. The course sections are in `sections/`, and the coffee project uses the same patterns: `ImageFolder` + `DataLoader`, a `nn.Module` model, the course's `train` and `test` functions, `state_dict` saving, and an Agent that decides on its own.

## Project layout

```
coffee_project/
├── config.py                  # all settings
├── data_utils.py              # datasets, transforms, DataLoaders
├── model.py                   # the nn.Module model + load_model()
├── engine.py                  # train() and test() (course functions)
├── train.py                   # STEP 1: train, saves coffee_model.pt
├── test.py                    # STEP 2: test on the test split
├── agent.py                   # STEP 3: the Agent class
├── run_agent.py               # STEP 4: run the agent on new_beans/
├── requirements.txt
├── tests/make_demo_inputs.py  # creates a broken file + non-bean image for the demo
├── sections/                  # course lessons as runnable scripts (01 to 09)
├── data/USK-Coffee/           # PUT THE DATASET HERE
├── new_beans/                 # images to grade
└── output/                    # created by the agent
```

## Step 0: Put the project in place

1. Create the folder `coffee_project` and put all these files inside it.
2. Put the dataset in `data/USK-Coffee/` with `train`, `val`, `test`, and inside each: `defect`, `longberry`, `peaberry`, `premium`.

## Step 1: Install

```bash
pip install -r requirements.txt
```

On Google Colab, upload the zip, then run `!unzip coffee_project.zip` and `%cd coffee_project`. Set **Runtime → Change runtime type → T4 GPU**.

## Step 2: (Optional) Run the course sections

```bash
python sections/01_tensors.py
python sections/02_autograd.py
python sections/03_linear_regression.py
python sections/04_mlp_regression.py
python sections/05_custom_modules.py
python sections/06_fashion_mnist_classifier.py
python sections/07_layers.py
python sections/08_save_load_compile.py
python sections/09_optuna.py
```

## Step 3: Train

```bash
python train.py
```

Takes about 10 to 20 minutes on a T4 GPU. The best epoch is saved to `coffee_model.pt`.

## Step 4: Test

```bash
python test.py
```

This is the test accuracy. Write it in the report.

## Step 5: Run the Agent

```bash
python tests/make_demo_inputs.py   # optional: adds a broken file and a non-bean image
python run_agent.py
```

Results: `output/<class>/` folders, `output/needs_review/`, `output/log.txt`, and `output/summary.json`.

## How the Agent meets the requirements

| Requirement | Where |
|---|---|
| Clear goal | Grade each bean and sort it into folders |
| Perception | `CoffeeGradeAgent.perceive()` |
| Decision making | `CoffeeGradeAgent.decide()`: direct, then TTA, then review |
| Action | `CoffeeGradeAgent.act()` |
| Autonomy | `CoffeeGradeAgent.run()` processes every image with no input |
| Error handling | Broken files are logged as FAILED and skipped |
| Evaluation | `log.txt` and `summary.json` with the automatic decision rate |

## Tips for the report

- Test accuracy from `test.py` is the main result. Compare it with the paper's result.
- Show the Agent's `summary.json` with `auto_decision_rate`.
- Show the demo: the broken file and the gray image are handled without stopping the run.
