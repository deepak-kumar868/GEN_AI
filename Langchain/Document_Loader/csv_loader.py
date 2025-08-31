from langchain_community.document_loaders import CSVLoader
import os

file_path=os.path.abspath('Social_Network_Ads.csv')

loader=CSVLoader(file_path)
docs=loader.load()
print(docs[1])