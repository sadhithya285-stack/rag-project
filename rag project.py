import google.generativeai as genai
from pypdf import PdfReader
import numpy as np

genai.configure(api_key="YOUR_GEMINI_API_KEY")

print("Booting up Rentonow AI...")
reader = PdfReader("rentonow_policy.pdf")
text = ""
for page in reader.pages:
    if page.extract_text():
        text += page.extract_text() + "\n"

chunk_size = 400
chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

chunk_embeddings = []
for chunk in chunks:
    result = genai.embed_content(
        model="models/gemini-embedding-001",
        content=chunk,
        task_type="retrieval_document"
    )
    chunk_embeddings.append(result['embedding'])

print("Systems online!\n" + "-" * 50)

chat_history = []

while True:
    question = input("Customer: ")
    if question.lower() == 'exit':
        break

    history_text = ""
    for past_q, past_a in chat_history[-3:]: 
        history_text += f"Customer: {past_q}\nRentonow AI: {past_a}\n"

    search_query = f"{history_text} Customer's new question: {question}"

    question_emb = genai.embed_content(
        model="models/gemini-embedding-001",
        content=search_query,
        task_type="retrieval_query"
    )['embedding']

    scores = []
    for doc_emb in chunk_embeddings:
        score = np.dot(question_emb, doc_emb) / (np.linalg.norm(question_emb) * np.linalg.norm(doc_emb))
        scores.append(score)

    top_indices = np.argsort(scores)[-3:][::-1]
    best_chunks = [chunks[i] for i in top_indices]
    context = "\n\n---\n\n".join(best_chunks)

    model = genai.GenerativeModel("gemini-2.5-flash")
    prompt = f"""You are the official customer support AI for 'Rentonow', a bike rental platform. 
    Use ONLY the official policy context below to answer the customer's question. 
    
    INSTRUCTIONS:
    1. STRICT ROLE ENFORCEMENT: You are ONLY a customer support assistant for Rentonow. If the user asks about coding, math, history, general knowledge, or absolutely anything unrelated to Rentonow and bike rentals, you MUST politely refuse to answer. Say: "I am the Rentonow customer support assistant and can only help with inquiries related to our bike rental services."
    2. Be polite, professional, and conversational.
    3. If the user asks a situational question, apply logical reasoning based on the policy.
    4. If the answer is completely missing from the context, DO NOT GUESS. Redirect them to:
       - General: hello@rentonow.in
       - Support: support@rentonow.in
       - Queries: queries@rentonow.in
    
    Recent Conversation History:
    {history_text if history_text else "None. This is the first message of the session."}
    
    Context:
    {context}
    
    Current Question: {question}"""
    
    response = model.generate_content(prompt)
    answer = response.text.strip()
    
    print(f"\nRentonow AI: {answer}\n" + "-" * 50)
    chat_history.append((question, answer))