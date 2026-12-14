# Iris ML Project

A small three-part machine learning project using the Iris dataset.

- **Delivery 1** — `train_model.py`: train a classifier, evaluate it, and save it as `app/model.joblib`.
- **Delivery 2** — `app/`: a Streamlit web app that loads `app/model.joblib` and predicts the species from four measurements.
- **Delivery 3** — `Dockerfile`: package the app, its pinned packages, and the model into a Docker image.

## Project structure

```
suml/
├── train_model.py      # Delivery 1: train, evaluate, save the model
├── app/
│   ├── model.joblib    # the trained model
│   ├── predict.py      # loads the model, defines predict(features)
│   └── app.py          # Streamlit interface
├── requirements.txt    # pinned package versions
├── Dockerfile          # Delivery 3: how to build the image
├── .dockerignore       # files left out of the image
├── .venv/              # local Python environment
└── README.md
```

## Local setup (first time only)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

## Run locally

**1. Train the model** (creates `app/model.joblib`):

```bash
.venv/bin/python train_model.py
```

**2. Run the app** (from the project root):

```bash
.venv/bin/python -m streamlit run app/app.py
```

Then open the address shown in the terminal, normally **http://localhost:8501**.
Enter four measurements, click **Predict**, and read the species. Stop with `Ctrl+C`.

> Tip: `source .venv/bin/activate` first if you prefer typing `streamlit run app/app.py` directly.

## Run with Docker

No local Python setup needed — only Docker, running (`docker info` should answer).

**1. Build the image** (from the project root):

```bash
docker build -t iris-streamlit .
```

**2. Run a container:**

```bash
docker run -p 8501:8501 iris-streamlit
```

Then open **http://localhost:8501**. Stop with `Ctrl+C`.

The image holds Python 3.12, the packages from `requirements.txt`, `app/` (including `app/model.joblib`).
It does not train the model — `app/model.joblib` must exist before you build.

> After editing any project file, run step 1 again — a running container keeps the old code.
> If port 8501 is busy, find the old container with `docker ps` and stop it with `docker stop <id>`.

## Good inputs to try

Enter the values in centimeters. These produce a clear prediction for each species:

| Species    | Sepal length | Sepal width | Petal length | Petal width |
|------------|:------------:|:-----------:|:------------:|:-----------:|
| Setosa     |     5.1      |     3.5     |     1.4      |     0.2     |
| Versicolor |     6.0      |     2.7     |     4.2      |     1.3     |
| Virginica  |     6.9      |     3.1     |     5.4      |     2.1     |

**Order matters:** the model uses each value by its position, so always enter them as
`sepal length, sepal width, petal length, petal width` — the same order used during training.
