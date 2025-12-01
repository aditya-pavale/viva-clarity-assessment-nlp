import pandas as pd

# Load your dataset (uncomment if you're loading from a file)
df = pd.read_excel('Final_ML_Dataset_Updated.xlsx')

# Print value counts (default, sorted by count)
print('Class Sample Counts:')
print(df['Label'].value_counts())

# Print value counts sorted by label value
print('\nClass Sample Counts (Sorted by Label):')
print(df['Label'].value_counts().sort_index())

# Print as dictionary
print('\nClass Sample Counts as Dictionary:')
print(df['Label'].value_counts().to_dict())
