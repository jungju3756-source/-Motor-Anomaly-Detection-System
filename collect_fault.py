import io
import os
import pandas as pd
from flask import Flask, request

# 고장 유형 설정 (fault1 / fault2 / fault3)
FAULT_CLASS = "fault1"

SAVE_DIR = os.path.join("training-data-new", FAULT_CLASS)
PORT = 5000

app = Flask(__name__)
count = 0
os.makedirs(SAVE_DIR, exist_ok=True)


def parse_csv(raw):
    csv_text = raw.decode("ascii", errors="ignore")
    valid_chars = set("0123456789-.,\n\r")
    csv_text = "".join(c for c in csv_text if c in valid_chars)
    df = pd.read_csv(io.StringIO(csv_text), header=None, names=["X", "Y", "Z"],
                     on_bad_lines="skip").dropna()
    n = len(df)
    if n < 50:
        raise ValueError(f"Too few rows: {n}")
    if n >= 200:
        df = df.iloc[:200]
    else:
        pad = df.iloc[[-1] * (200 - n)]
        df = pd.concat([df, pad], ignore_index=True)
    return df


@app.route("/predict", methods=["POST"])
def collect():
    global count
    try:
        df = parse_csv(request.data)
        file_path = os.path.join(SAVE_DIR, f"{count:04d}.csv")
        df.to_csv(file_path, header=False, index=False)
        count += 1
        print(f"[{FAULT_CLASS}] {count:04d}.csv saved  (total: {count})")
        return f"OK {count:04d}"
    except Exception as e:
        print(f"[ERROR] {e}")
        return f"ERROR: {e}", 400


if __name__ == "__main__":
    print("=" * 45)
    print(f"Fault Data Collection Server  [{FAULT_CLASS}]")
    print(f"Saving to: {SAVE_DIR}")
    print("Ctrl+C to stop")
    print("=" * 45)
    app.run(host="0.0.0.0", port=PORT)
