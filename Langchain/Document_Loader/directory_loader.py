from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader
import os

file_path = os.path.abspath("books")
loader=DirectoryLoader(
    path=file_path,
    glob='*.pdf',
    loader_cls=PyPDFLoader
)

docs=loader.load()
print(docs[0])