import pandas as pd
import numpy as np

pkl_path = "failure100.pkl"
df = pd.read_pickle(pkl_path)

print("=== 기본 정보 ===")
print("shape:", df.shape)
print("columns:", df.columns.tolist())
print("\n=== dtypes ===")
print(df.dtypes)

print("\n=== 결측치 개수 ===")
print(df.isna().sum())

print("\n=== 상위 5개 행 ===")
print(df.head())

print("\n=== failureType 분포 ===")
if "failureType" in df.columns:
    # failureType이 리스트/중첩 형태일 수 있어서 길이 확인
    print(df["failureType"].apply(lambda x: len(x) if isinstance(x, list) else 0).value_counts())
    print(df["failureType"].head())

print("\n=== waferMap 형태 샘플 ===")
if "waferMap" in df.columns:
    sample = df["waferMap"].iloc[0]
    print("type:", type(sample))
    if isinstance(sample, np.ndarray):
        print("shape:", sample.shape, "dtype:", sample.dtype)
    else:
        print("value:", sample)

print("\n=== info() ===")
df.info()