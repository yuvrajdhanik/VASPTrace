# VASPTrace – Ethereum wallet attribution
Data in `data/`: Kaggle `transaction_dataset.csv` and `labels.csv` (built from dawsbot/eth-labels: `python build_labels.py path/to/accounts.csv`).
1. `python -m pip install -r requirements.txt`
2. `python train.py`  (`--force` to retrain)
3. Copy `.env.example` to `.env`, add ETHERSCAN_API_KEY (live tracing)
4. `streamlit run app.py`
Offline models are unsupervised (classes only validate). Live tracing uses real exchange/mixer/bridge labels.
