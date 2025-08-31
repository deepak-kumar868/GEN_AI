from nltk.tokenize import sent_tokenize
import nltk
import os
# Download the punkt tokenizer
# nltk.data.path.append('C:\\Users\\DEEPAKUM\\AppData\\Roaming\\nltk_data')

# Re-download punkt to ensure it's correctly installed
nltk.download('punkt')

corpus="""Hello welcome, to My House, I am expert in nlp with machine learning and deep learning. I am best in the world"""

# Tokenize
sentences = sent_tokenize(corpus)
print(sentences)
