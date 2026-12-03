# MAIP role-based Streamlit demo

Run: `pip install -r requirements.txt && streamlit run main.py`

Place `best_small.pt` beside main.py.

Demo login: User `person` / `person`; Admin `admin` / `admin`.
User has Home and Detections. Admin also has Knowledge Base, Prompt & Scenario Management, and Admin Review.

Dashboard figures are randomized demo baselines, with current-session crack inference counts added to the crack total. PDFs and review records are stored locally. PDF RAG and LLM-generated solutions are not implemented. Hardcoded credentials are demo-only; use secure authentication for deployment.
