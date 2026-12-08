import os
import re
import glob
import time

from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()  

DATA_DIR = "data"
DB_DIR = "chroma_store"

def load_transcripts():

    docs = []
    for path in glob.glob(f"{DATA_DIR}/*.vtt"):
        lines = []
        for line in open(path):
            line = line.strip()
            if not line or line == "WEBVTT" or "-->" in line:
                continue
            lines.append(line)
        text = " ".join(lines)

        session = re.search(r"Session[ _]*(\d+)", path).group(1)

        docs.append(Document(page_content=text, metadata={"session": session}))

    return docs


def load_store():
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")


    if os.path.exists(DB_DIR):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    docs = load_transcripts()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    ).split_documents(docs)

    vectorstore = Chroma(embedding_function=embeddings, persist_directory=DB_DIR)

    batch_size = 90
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        print(f"Adding batch {i//batch_size + 1} of {(len(chunks)-1)//batch_size + 1}...")
        vectorstore.add_documents(batch)
        if i + batch_size < len(chunks):
            print("Sleeping for 60 seconds to avoid rate limit...")
            time.sleep(60)

    return vectorstore


def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 3})


if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke("difference between model and application eval")
    
    for r in results:
        print(f"[Session {r.metadata['session']}] {r.page_content[:150]}...\n")