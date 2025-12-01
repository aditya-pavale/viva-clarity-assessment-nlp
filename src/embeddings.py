import pandas as pd
from transformers import BertTokenizer, BertModel
import torch

# Load the Excel dataset
df = pd.read_excel('Final_ML_Dataset_Updated.xlsx')

# Remove rows where Student column is empty or NaN after stripping
df['Student'] = df['Student'].astype(str).str.strip()
df = df[df['Student'].replace('', pd.NA).notna()]

df = df[~(df['Label'] == 0)]
df = df[~(df['Label'] == '0')]  


tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

@torch.no_grad()
def get_cls_embedding(text):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
    outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    return cls_embedding

# Generate BERT embeddings for Student column
embeddings = df['Student'].apply(get_cls_embedding)
embedding_dim = embeddings.iloc[0].shape[0]
embeddings_df = pd.DataFrame(embeddings.tolist(), columns=[f'bert_{i}' for i in range(embedding_dim)])

# Concatenate original columns and BERT embeddings
final_df = pd.concat([df.reset_index(drop=True), embeddings_df], axis=1)

# Save to Excel file (or .csv if you prefer)
final_df.to_excel('student_teacher_with_bert.xlsx', index=False)
