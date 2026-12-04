SEED = 42

# data
DATA_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
FULL_CSV = "data/PhiUSIIL_Phishing_URL_Dataset.csv"
SAMPLE_CSV = "data/sample/phiusiil_sample.csv"
SAMPLE_SIZE = 5000

# columns
LABEL_COL = "label"        # raw file: 1 = legitimate, 0 = phishing
GROUP_COL = "Domain"       # used for the domain-grouped split
TEXT_COLS = ["FILENAME", "URL", "Domain", "TLD", "Title"]

# experiment settings
SPLITS = ["random", "domain_grouped"]   # see src/experiments.py: make_splits
SAMPLE_SEEDS = [42]                     # sample run: fast functionality check
FULL_SEEDS = [42, 43, 44]               # full run: repeated splits give mean and std
THRESHOLD = 0.5                         # fixed decision threshold for precision/recall/F1/FPR

# model hyperparameters (fixed, no tuning on the test set)
RF_TREES = 100
XGB_TREES = 300
XGB_DEPTH = 6
XGB_LR = 0.1