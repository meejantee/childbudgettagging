import pandas as pd
import numpy as np

df = pd.DataFrame({
    'col1': ["A", "B"],
    'col2': ["90\n-", "100"],
    'col3': ["foo", "bar"]
})

def pad_row(row):
    max_len = 1
    for val in row:
        if isinstance(val, list):
            max_len = max(max_len, len(val))

    padded_row = []
    for val in row:
        if isinstance(val, list):
            padded_row.append(val + [np.nan] * (max_len - len(val)))
        else:
            padded_row.append([val] * max_len)
    return pd.Series(padded_row, index=row.index)

# 1. Convert to lists properly
for col in df.columns:
    df[col] = df[col].astype(str).apply(lambda x: x.split('\n') if '\n' in x else x)

print("Properly split:")
print(df)

# 2. Pad rows
df = df.apply(pad_row, axis=1)

print("Padded:")
print(df)

# 3. Explode
df = df.explode(list(df.columns)).reset_index(drop=True)

print("Exploded properly:")
print(df)
