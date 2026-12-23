import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, LabelEncoder

df = pd.DataFrame({
    'age': [25, None, 40, 35, None],
    'income': [30000, 45000, None, 80000, 52000],
    'city': ['Chennai', 'Mumbai', None, 'Chennai', 'Delhi'],
    'size': ['S', 'L', 'M', 'S', 'L']
})
target = ['No', 'Yes', 'Yes', 'No', 'Yes']

print("=== Step 1: Original DataFrame ===")
print(df)

simple_df = df.copy()
age_imputer = SimpleImputer(strategy='median')
income_imputer = SimpleImputer(strategy='median')
city_imputer = SimpleImputer(strategy='most_frequent')

simple_df[['age']] = age_imputer.fit_transform(simple_df[['age']])
simple_df[['income']] = income_imputer.fit_transform(simple_df[['income']])
simple_df[['city']] = city_imputer.fit_transform(simple_df[['city']])

print("\n=== Step 2: After SimpleImputer (median for age/income, most_frequent for city) ===")
print(simple_df)

knn_df = df.copy()
knn_imputer = KNNImputer(n_neighbors=2)
knn_df[['age', 'income']] = knn_imputer.fit_transform(knn_df[['age', 'income']])

print("\n=== Step 3: KNNImputer Comparison on Numeric Columns (age, income) ===")
print(knn_df[['age', 'income']])

encoded_df = simple_df.copy()

ohe = OneHotEncoder(sparse_output=False)
city_encoded = ohe.fit_transform(encoded_df[['city']])
city_cols = ohe.get_feature_names_out(['city'])
city_encoded_df = pd.DataFrame(city_encoded, columns=city_cols, index=encoded_df.index)

oe = OrdinalEncoder(categories=[['S', 'M', 'L']])
encoded_df['size_encoded'] = oe.fit_transform(encoded_df[['size']])

final_df = pd.concat([encoded_df.drop(columns=['city', 'size']), city_encoded_df], axis=1)

print("\n=== Step 4: After OneHotEncoder (city) and OrdinalEncoder (size: S<M<L) ===")
print(final_df)

le = LabelEncoder()
target_encoded = le.fit_transform(target)
final_df['target_encoded'] = target_encoded

print("\n=== Step 5: Final Encoded DataFrame (with LabelEncoded Target) ===")
print(final_df)
print("\nTarget classes mapping:", dict(zip(le.classes_, le.transform(le.classes_))))