from langchain_community.document_loaders import WebBaseLoader

loader=WebBaseLoader("https://www.youtube.com/watch?v=KE5rKBHdqRs&list=WL&index=9")
docs=loader.load()
print(docs[0])