import pandas as pd
import numpy as np

# Reproducibility
np.random.seed(42)

ROWS = 5000

attack_types = np.random.choice(
    ["Normal", "DDoS", "MITM", "BruteForce", "Spoofing", "Malware"],
    ROWS,
    p=[0.55, 0.15, 0.10, 0.10, 0.05, 0.05]
)

# Generate sender IPs (fixed pool so encoder can be fitted)
ip_pool = [f"192.168.1.{i}" for i in range(1, 51)] + \
          [f"10.0.0.{i}"    for i in range(1, 21)] + \
          [f"172.16.0.{i}"  for i in range(1, 11)]

data = {
    "packet_size":      np.random.randint(50, 1500, ROWS),
    "protocol":         np.random.randint(0, 3, ROWS),          # 0=TCP, 1=UDP, 2=ICMP
    "auth_failed":      np.random.randint(0, 2, ROWS),
    "request_rate":     np.random.uniform(1, 200, ROWS).round(2),
    "encrypted":        np.random.randint(0, 2, ROWS),
    "sender_address":   np.random.choice(ip_pool, ROWS),
    "throughput":       np.random.uniform(0.1, 100.0, ROWS).round(2),
    "packets_dropped":  np.random.randint(0, 500, ROWS),
    "delay_time":       np.random.uniform(0.01, 5.0, ROWS).round(3),
    "packets_received": np.random.randint(0, 10000, ROWS),
    "attack":           attack_types,
}

# Make attack patterns realistic
for i in range(ROWS):
    if attack_types[i] == "DDoS":
        data["request_rate"][i]     = np.random.uniform(150, 200)
        data["packets_dropped"][i]  = np.random.randint(200, 500)
        data["packet_size"][i]      = np.random.randint(50, 200)
    elif attack_types[i] == "BruteForce":
        data["auth_failed"][i]      = 1
        data["request_rate"][i]     = np.random.uniform(100, 200)
    elif attack_types[i] == "MITM":
        data["encrypted"][i]        = 0
        data["delay_time"][i]       = np.random.uniform(2.0, 5.0)
    elif attack_types[i] == "Malware":
        data["packets_dropped"][i]  = np.random.randint(100, 300)
        data["throughput"][i]       = np.random.uniform(0.1, 10.0)

df = pd.DataFrame(data)

import os
os.makedirs("dataset", exist_ok=True)
df.to_csv("dataset/iot_security_dataset.csv", index=False)

print("Dataset generated successfully!")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Attack distribution:")
print(df["attack"].value_counts())
