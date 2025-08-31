import json
import csv

# Load JSON data
with open('response.json', 'r', encoding='utf-8') as json_file:
    data = json.load(json_file)

# Ensure the JSON is a list of dictionaries
if isinstance(data, dict):
    data = [data]

# Write CSV data
with open('fcc_data.csv', 'w', newline='', encoding='utf-8') as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=data[0].keys())
    writer.writeheader()
    writer.writerows(data)

print("Conversion complete. CSV file saved as 'output.csv'.")
