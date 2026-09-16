import pandas as pd

df = pd.DataFrame({
    'col1': ["A", "B"],
    'col2': ["90\n-", "100"],
    'col3': ["foo", "bar"]
})

# Mock the current broken logic
for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].apply(lambda x: str(x).split('\n') if isinstance(x, str) and '\n' in x else x)

print("Before Explode:")
print(df)

try:
    df = df.explode(list(df.columns))
    print("Success")
except ValueError as e:
    print(f"FAILED: {e}")
