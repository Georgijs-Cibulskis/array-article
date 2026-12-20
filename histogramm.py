import pandas as pd
import matplotlib.pyplot as plt

# 1. Load CSV file
df = pd.read_csv("StartDatasets/WELFake_DatasetWithTitleUTF8.csv")

# 2. Select the text column
texts = (df['title'].fillna('') + ' ' + df['text'].fillna('')) # Combine title and text if needed
# texts = df["text"].fillna('').str.strip()
texts = texts[texts != '']

# 3. Split texts into words and count them
word_counts = texts.apply(lambda x: len(x.split()))

# 4. Show basic statistics
print("Dataset statistics:")
print("Total samples:", len(word_counts))
print("Min length:", word_counts.min())
print("Max length:", word_counts.max())
print("Average length:", word_counts.mean())

# Find the index of the longest text
longest_index = word_counts.idxmax()
print("Index of the longest text:", longest_index)

# Optional: print the text itself
print("Longest text:")
print(df.loc[longest_index, "text"])

# Percentiles
p80 = word_counts.quantile(0.80)
p90 = word_counts.quantile(0.90)
p95 = word_counts.quantile(0.95)
p99 = word_counts.quantile(0.99)

print("\nPercentiles:")
print("80th percentile:", p80)
print("90th percentile:", p90)
print("95th percentile:", p95)
print("99th percentile:", p99)

# 5. Plot distribution
plt.figure(figsize=(12,6))

counts, bins, patches = plt.hist(word_counts, bins=30, edgecolor='black')

# Percentile lines
plt.axvline(p80, linestyle='--',  linewidth=3, color='blue', label=f"80th percentile ({int(p80)})")

plt.axvline(p90, linestyle='--', linewidth=3, color='green', label=f"90th percentile ({int(p90)})")

plt.axvline(p95, linestyle='--',  linewidth=3, color='orange', label=f"95th percentile ({int(p95)})")

plt.axvline(p99, linestyle='--', linewidth=3, color='red', label=f"99th percentile ({int(p99)})")

plt.title("Distribution of word counts in text samples (WELFake with titles)")
plt.xlabel("Word count")
plt.ylabel("Text samples")

plt.xticks(bins, rotation=45)

plt.legend()

plt.show()