App = graduate-student research assistant

Located in app.py. 

This is a Gradio chat client that helps with finding and cataloguing papers. 

Service 1 - It API calls OpenAlex API. 

Service 2 - It uses hybrid RAG to embed the API call into a ChromaDB (persistent), allowing you to query the paper. 

Service 3 - It can function all a bibliography tool to store it in a bibliography memory. 

The chatbot uses gateway and includes guardrails. 