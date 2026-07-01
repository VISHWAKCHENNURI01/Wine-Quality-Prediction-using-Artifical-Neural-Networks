import urllib.request
import sys

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
OUT = "wine_data.csv"

print(f"Downloading {URL} ...")
try:
    with urllib.request.urlopen(URL) as resp:
        raw = resp.read().decode("utf-8")
except Exception as e:
    print("Download failed:", e)
    sys.exit(1)

# The source file is semicolon-delimited. Convert to comma-delimited for compatibility.
converted = raw.replace(";", ",")
with open(OUT, "w", encoding="utf-8") as f:
    f.write(converted)

print(f"Saved {OUT}")
