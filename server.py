import io
import socket
import joblib
import pandas as pd
from datetime import datetime
from feature_extraction import _time_features, _freq_features

MODEL_PATH  = "model.pkl"
SCALER_PATH = "scaler.pkl"
HOST        = "0.0.0.0"
PORT        = 5000

model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


def parse_csv(data: bytes):
    text = data.decode("ascii", errors="ignore")
    valid = set("0123456789-.,\n\r")
    text = "".join(c for c in text if c in valid)

    df = pd.read_csv(io.StringIO(text), header=None, names=["X", "Y", "Z"],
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


def predict(df):
    features = {}
    for axis in ["X", "Y", "Z"]:
        sig = df[axis].values.astype(float)
        features.update(_time_features(sig, axis))
        features.update(_freq_features(sig, axis))
    X = pd.DataFrame([features])[list(features.keys())]
    X_scaled = scaler.transform(X)
    result = model.predict(X_scaled)[0]
    score  = model.decision_function(X_scaled)[0]
    return ("NORMAL" if result == 1 else "FAULT"), float(score)


def handle(conn, addr):
    response = "HTTP/1.0 400 Bad Request\r\n\r\nERROR"
    try:
        conn.settimeout(3.0)
        raw = b""
        while True:
            try:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                raw += chunk
            except socket.timeout:
                break  # 더 이상 데이터 없음 → 처리 시작

        # HTTP body 추출
        sep = raw.find(b"\r\n\r\n")
        body = raw[sep + 4:] if sep >= 0 else raw

        df = parse_csv(body)
        label, score = predict(df)

        now = datetime.now().strftime("%H:%M:%S")
        if label == "NORMAL":
            print(f"[{now}]  [OK]   NORMAL  (score: {score:+.4f})")
        else:
            print(f"[{now}]  [!!]   FAULT   (score: {score:+.4f})  <-- ANOMALY")

        response = f"HTTP/1.0 200 OK\r\nContent-Type: text/plain\r\n\r\n{label} (score: {score:.4f})"

    except Exception as e:
        print(f"[ERROR] {addr[0]} - {e}")

    finally:
        try:
            conn.sendall(response.encode())
        except:
            pass
        conn.close()


def main():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(5)

    print("=" * 45)
    print("  Motor Anomaly Detection  |  Live Monitor")
    print(f"  Listening on {HOST}:{PORT}")
    print("=" * 45)

    while True:
        conn, addr = srv.accept()
        handle(conn, addr)


if __name__ == "__main__":
    main()
