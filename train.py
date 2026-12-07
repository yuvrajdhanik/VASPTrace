"""python train.py            -> builds labels if needed, then trains the Ethereum model (skipped if already trained)
   python train.py --force   -> retrain"""
import os, sys
from core import load_ethereum, train, build_labels

# step 0: real exchange/mixer/bridge labels (data/labels.csv), built from the eth-labels accounts.csv if needed
if not os.path.exists("data/labels.csv"):
    if os.path.exists("data/accounts.csv"):
        print("building data/labels.csv from data/accounts.csv ..."); print(len(build_labels("data/accounts.csv")), "labels")
    else:
        print("NOTE: data/labels.csv missing -> live traces will find no exchanges. Copy labels.csv (or eth-labels accounts.csv) into data/.")

DATA = "data/transaction_dataset.csv"
if not os.path.exists(DATA):
    print(f"SKIPPED, missing: {DATA}")
elif os.path.exists("models/ethereum/bundle.joblib") and "--force" not in sys.argv:
    print("already trained - skipped (use --force to retrain)")
else:
    F, C = load_ethereum(DATA)
    print("wallets", len(F), C.value_counts().to_dict())
    train(F, C)
    print("\nAll done. Now run: streamlit run app.py")
