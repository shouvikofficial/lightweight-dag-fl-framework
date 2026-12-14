![Lightweight DAG Federated Learning Framework](docs/cover.svg)

# Lightweight DAG Federated Learning Framework

A research framework that records federated-learning model updates on a lightweight DAG ledger instead of a traditional linear blockchain.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Flower](https://img.shields.io/badge/Flower-Federated%20Learning-5B8DEF?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

## Overview

Federated learning lets multiple clients train a shared model without centralising their raw data, but the system still needs a trustworthy record of who submitted which model update. This project, built by Shouvik Dhali as part of his research and development work, explores a directed acyclic graph (DAG) ledger for that record: each client update becomes a transaction referencing earlier tips of the graph, so updates can be validated and appended without waiting for a single linear chain of blocks.

The repository combines the DAG ledger with a full experimentation setup — federated training, local training, privacy and security modules, a dashboard, and benchmark/evaluation scripts — so the approach can be compared against more traditional designs.

## Key Features

- **DAG ledger for model updates** — transactions carry a client ID, a hash of the model update, and an accuracy value; new transactions reference selected DAG tips (`main.py`, `blockchain/`).
- **Transaction validation** — a dedicated DAG validator checks transactions before they are added and marked validated.
- **Tip selection strategies** — both random tip selection and highest-accuracy tip selection are implemented and demonstrated in `main.py`.
- **Federated training workflow** — separate server and client entry points (`run_server.py`, `run_client.py`) built around the Flower federated-learning library, plus a standalone local-training script (`train_local.py`).
- **Privacy and security modules** — dedicated `privacy/` and `security/` packages, with `tensorflow-privacy` and `cryptography` in the dependency list.
- **Benchmarks and analysis** — scripts for Byzantine-attack benchmarking (`benchmark_byzantine_attacks.py`), DAG-vs-traditional comparison (`benchmark_dag_vs_traditional.py`), ensemble evaluation, Grad-CAM generation, UMAP plotting, metrics reporting, and thesis-figure generation.
- **API and dashboard** — FastAPI/Uvicorn and Streamlit are included for serving and visualising the system (`dashboard/`).

## Tech Stack

- **Language:** Python
- **Deep learning:** TensorFlow / Keras
- **Federated learning:** Flower (`flwr`)
- **Data & imaging:** NumPy, pandas, scikit-learn, OpenCV, Pillow
- **Privacy & security:** TensorFlow Privacy, `cryptography`
- **API & dashboard:** FastAPI, Uvicorn, Streamlit
- **Storage & utilities:** SQLAlchemy, NetworkX, Matplotlib, Seaborn, Protocol Buffers, `python-dotenv`, Joblib

## Project Structure

```text
lightweight-dag-fl-framework/
├── blockchain/       # DAG structure, validator, tip selection, hashing, transactions
├── communication/    # Client–server communication layer
├── dashboard/        # Visualisation dashboard
├── dataset/          # Dataset handling
├── federated/        # Federated-learning logic
├── models/           # Model definitions
├── preprocessing/    # Data preprocessing
├── privacy/          # Privacy mechanisms
├── security/         # Security mechanisms
├── main.py           # Minimal DAG ledger demo (three client transactions)
├── run_server.py     # Federated server entry point
├── run_client.py     # Federated client entry point
├── train_local.py    # Local (non-federated) training
├── benchmark_*.py    # Byzantine-attack and DAG-vs-traditional benchmarks
└── requirements.txt
```

## Getting Started

```bash
git clone https://github.com/shouvikofficial/lightweight-dag-fl-framework.git
cd lightweight-dag-fl-framework
pip install -r requirements.txt
```

An `.env.example` file is included — copy it to `.env` and set the per-client HMAC signing secrets (`CLIENT_1_HMAC_SECRET` … `CLIENT_4_HMAC_SECRET`) for your environment before running the full system. Never commit real secret values.

To see the DAG ledger in isolation, run the self-contained demo, which creates three client transactions, validates them, saves the ledger, and prints the resulting DAG tips:

```bash
python main.py
```

For federated training, start the server first (`python run_server.py`; it listens on `0.0.0.0:8080` by default and runs a FedProx strategy built on Flower's FedAvg, recording client updates to the shared DAG ledger), then connect clients with `run_client.py` in separate terminals (a `start_training.ps1` helper is included for Windows/PowerShell).

## Related Projects

This is one of three related federated-learning/blockchain research repositories: see also [FL-WITH-BLOCKCHAIN](https://github.com/shouvikofficial/FL-WITH-BLOCKCHAIN) and [FederatedFL_Blockchain](https://github.com/shouvikofficial/FederatedFL_Blockchain).

## Author

**Shouvik Dhali** — CSE graduate, research & development

- GitHub: https://github.com/shouvikofficial
- Portfolio: https://shouvikdhali.vercel.app/
- LinkedIn: https://www.linkedin.com/in/mehshouvik420
