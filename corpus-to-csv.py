import os
import csv

# Path to the parent folder containing subfolders
parent_folder = 'subcorpora'
output_csv = 'AI_corpus.csv'

# Collect rows for the CSV
rows = []

# Traverse subfolders and files
for subfolder in sorted(os.listdir(parent_folder)):
    subfolder_path = os.path.join(parent_folder, subfolder)

    if os.path.isdir(subfolder_path):
        for filename in sorted(os.listdir(subfolder_path)):
            if filename.endswith('.txt'):
                file_path = os.path.join(subfolder_path, filename)
                user = filename.split('_')[0]
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read().strip()

                rows.append({
                    'subcorpus': subfolder,
                    'user': user,
                    'text': text})

# Write to CSV
with open(output_csv, 'w', encoding='utf-8', newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=['subcorpus', 'user', 'text'])
    writer.writeheader()
    writer.writerows(rows)

print(f"CSV file created: {output_csv}")
