# Coach - Career Launchpad AI Agent

Coach is an AI career coach for college business analytics students. It turns a student's
classes, jobs, clubs, and projects into a clear career direction: it suggests roles that fit,
finds real job postings, compares the student's skills with a job, builds a semester-by-semester
plan from KU courses, clubs, and certifications, and helps with resume bullets and STAR
interview stories.

Built for BSAN 400 with LangChain (`create_agent`), OpenAI `gpt-4o-mini`, FAISS, and Streamlit.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit chat app. Keeps the chat history in `st.session_state`, has a resume upload and a Clear chat button. |
| `career_agent.py` | The agent: model, system prompt, tools, RAG lookup, and `ask_coach()`. |
| `career_tools.py` | The 4 tools the agent can call. |
| `build_faiss_index.py` | Run once to turn the PDFs in `rag_files/` into the `faiss_index/` vector store. |
| `rag_files/` | RAG documents: KU business analytics course descriptions, a STAR interview guide, and a fictional sample student's resume. |
| `tool_files/courses_clubs_certs.csv` | Catalog of KU courses, clubs, and certifications used by `build_semester_plan`. |
| `faiss_index/` | The saved vector store, loaded by the app. |

## Tools

| Tool | Type | What it does |
|---|---|---|
| `search_jobs` | API (Adzuna) | Current job postings by title and city: title, company, location, salary range, link. |
| `get_occupation_skills` | API (O*NET Web Services) | Skills and knowledge an occupation requires. |
| `skill_gap` | Python | Compares the student's skills with a job's skills and returns matched, missing, and match rate. |
| `build_semester_plan` | Python (pandas) | Maps missing skills to courses, clubs, and certifications from the CSV and spreads them across semesters. |

## RAG settings and why

- **chunk_size = 500, chunk_overlap = 50** (`build_faiss_index.py`): 500 characters keeps one course
  description, one resume job, or one STAR step together in a chunk. The class default of 150
  split them mid-sentence. The 50-character overlap keeps ideas that fall on a chunk edge.
- **k = 3** (`career_agent.py`, `ask_coach`): 3 chunks (about 1,500 characters) usually cover one
  course or resume section without filling the prompt with unrelated text.

## How to run it locally

1. Install the packages:
   ```
   pip install -r requirements.txt
   ```
2. Create a `.env` file in the project folder with your keys:
   ```
   OPENAI_API_KEY=...
   ADZUNA_APP_ID=...
   ADZUNA_APP_KEY=...
   ONET_API_KEY=...
   ```
   Free keys: Adzuna at developer.adzuna.com, O*NET at services.onetcenter.org.
3. (Only if you change the PDFs in `rag_files/`) rebuild the vector store:
   ```
   python build_faiss_index.py
   ```
4. Start the app:
   ```
   streamlit run app.py
   ```
   The terminal shows each question, the retrieved chunks, every tool call with its arguments
   and result, and the final answer.

## Deployment

On Streamlit Community Cloud the same four keys are stored in the app's **Secrets** settings,
never in the code or the repo.
