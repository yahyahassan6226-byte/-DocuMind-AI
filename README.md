# 📚 DocuMind AI

## 🚀 Live Demo

**Try DocuMind AI here:**

[Launch DocuMind AI](https://documind-ai-yahye.streamlit.app)

Upload a PDF document and ask questions about its content using AI.

**An AI-powered PDF assistant built with Python, Streamlit, and OpenAI.**

DocuMind AI allows users to upload PDF documents and ask questions about their content using Retrieval-Augmented Generation (RAG). It retrieves relevant document passages and generates answers with page references.

## ✨ Features

- Upload PDF documents.
- Extract text and page information from PDFs.
- Split documents into searchable text chunks.
- Generate embeddings using OpenAI.
- Retrieve relevant passages using semantic similarity.
- Ask questions about uploaded documents.
- Generate AI-powered answers using OpenAI.
- Display source page citations.
- View and download chat history.
- Interactive Streamlit dashboard.

## 🛠️ Technologies

- Python
- Streamlit
- OpenAI API
- NumPy
- PyPDF
- python-dotenv

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/yahyahassan6226-byte/-DocuMind-AI.git
cd -DocuMind-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure your API key

Create a `.env` file in the project folder:

```env
OPENAI_API_KEY=your_openai_api_key
```

Never share or upload your API key.

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔍 How It Works

1. Upload a PDF document.
2. The application extracts its text.
3. The text is divided into smaller chunks.
4. OpenAI generates embeddings for the chunks.
5. Relevant chunks are retrieved based on the user's question.
6. OpenAI generates an answer using the retrieved context.
7. Source page references are included in the response.

## 🔐 Security

- API credentials are stored in environment variables.
- The `.env` file is excluded using `.gitignore`.

## 👨‍💻 Author

**Yahye Hassan Ahmed**

GitHub: [@yahyahassan6226-byte](https://github.com/yahyahassan6226-byte)

---

*Built as an AI engineering portfolio project.*