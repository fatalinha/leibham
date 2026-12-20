""" Leiden-Birmingham strategic collaboration
Meaning making and information integrity in the age of AI
28 May 2025 - Alina Karakanta

Usage: python3 separate-respondents.py <respondent_type> <txt_file_with_links> <folder_all_files> <output_folder> """
import os
import re
import sys
import shutil

# Paths
respondent = sys.argv[1]  #"individuals"
txt_file_with_links = sys.argv[2] #'/90-fr-9088-combined-responses/' + respondent + '_links.txt'
source_folder = sys.argv[3] #"/90-fr-9088-combined-responses/txt_merged/"
destination_folder = sys.argv[4] #'/90-fr-9088-combined-responses/' + respondent
os.makedirs(destination_folder, exist_ok=True)

# Read the single line from the txt file
with open(txt_file_with_links, 'r', encoding='utf-8') as f:
    line = f.read()

# Extract filenames after 'title=' and keep only the last part after '/'
# NOTE: all files:
filenames = re.findall(r'title="[^"]+/([^/"]+)"', line)# , individual (r'"title":\s*"([^"]+\.pdf)"', content)
#filenames = re.findall(r'"title": "[^"]+/([^/"]+)"', line)

# Convert .pdf filenames to .txt
#txt_filenames = [pdf_filename.replace('.pdf', '.txt') for pdf_filename in filenames]


# Move each file to the destination folder if it exists
for filename in filenames:
    full_name = (filename + ".txt")
    source_path = os.path.join(source_folder, full_name )
    dest_path = os.path.join(destination_folder,  full_name)

    if os.path.exists(source_path):
        # Rename the copied file
        extension = '_' + str(respondent) + '.txt'
        new_filename = full_name.replace('.pdf.txt', extension)

        dest_path = os.path.join(destination_folder, new_filename)
        shutil.copy(source_path, dest_path)

        #print(f"Copied: { full_name}")
    else:
        print(f"File not found: { full_name}")

print("File moving complete!")
