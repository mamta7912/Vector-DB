
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI


# Step 1: Load environment variables
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Gemini API key is missing.")

# Step 2: Initialize Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)

# Step 3: Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding Model Loaded..")

# Step 4: Access CSV and database directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(
    BASE_DIR, "documents", "PlacementInfo.csv"
)

DB_PATH = os.path.join(BASE_DIR, "vectorstores")

# Step 5: Load existing database or create a new one
if os.path.exists(DB_PATH) and os.listdir(DB_PATH):

    print("Loading existing FAISS Database..")

    vectordb = FAISS.load_local(
        DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

else:

    print("Reading your CSV..")

    loader = CSVLoader(
        file_path=CSV_PATH,
        encoding="utf-8-sig"
    )

    documents = loader.load()

    # Step 6: Chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=80
    )

    chunks = splitter.split_documents(documents)

    print("Total chunks:", len(chunks))

    # Step 7: Create vector database
    print("Creating vector Database..")

    vectordb = FAISS.from_documents(
        chunks,
        embeddings
    )

    vectordb.save_local(DB_PATH)

# Step 8: Create retriever
retriever = vectordb.as_retriever(
    search_kwargs={"k": 4}
)


# Step 9: RAG + Gemini fallback
def ask_ai(question):

    print("\nSearching in your placement data..")

    results = retriever.invoke(question)

    # Combine retrieved content
    context = "\n\n".join(
        doc.page_content for doc in results
    )

    if not context.strip():
        context = "No relevant information found in CSV."

    prompt = f"""
    You are an AI assistant providing honest placement information.

    Placement CSV information:
    {context}

    User question:
    {question}

    Follow these rules:

    1. First check whether CSV contains the answer.
    2. If answer is available in CSV:
       - Answer using CSV information only.
    3. If answer is not available in CSV:
       - Use general knowledge related to placements in India.
       - Mention that information was not found in CSV.
       - Provide sources when available.
    4. Never invent information.
    5. Give simple and practical answers.
    """

    print("\nGenerating response..")

    response = llm.invoke(prompt)

    return response.content


# Step 10: Ask question
res = ask_ai("What is binary search?")

print("\nAI Response:")
print(res)
