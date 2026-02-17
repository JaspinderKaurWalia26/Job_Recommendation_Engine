from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import logging

"""
Cosine Similarity:
Cosine similarity is better for text because it ignores length and focuses on meaning. Even if one text is short and another is long, cosine looks at the direction of their vectors (the ideas) rather than their size. It gives a simple score showing how similar the texts are, which works well even with very large texts, while Euclidean distance can get confused by text length and high-dimensional data.
"""
logging.basicConfig(level=logging.INFO,
        filename="app.log",
        format="%(asctime)s - %(levelname)s - %(message)s")
# Loading dataset
data = pd.read_csv("job_descriptions_dataset.csv")

# Sample resume
resume_text = "Developed responsive web apps using React and JavaScript"

def find_top_jobs(resume_text, job_list, top_k=3):
    if len(resume_text.split()) < 5:
        logging.warning("Resume too short for matching")
        return [] 

    docs = job_list + [resume_text]
    
    # TF-IDF vectorization
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(docs)
    
    # Computing cosine similarity
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    
    # Getting top k indices 
    top_indices = similarity_scores.argsort()[0][-top_k:][::-1]
    
    # Print top matches with scores
    logging.info("Top Job Matches for Resume:\n")
    print("Top Job Matches for Resume:\n")
    top_jobs = []
    for rank, idx in enumerate(top_indices, start=1):
        score = similarity_scores[0][idx]
        job_title = data["Job_Title"][idx]
        logging.info(f" {rank}: {job_title} (Score: {score:.2f})")
        top_jobs.append(job_title)
    
    # Returning the top job titles list
    return top_jobs

# Job descriptions list
job_list = data["Job_Description"].tolist()

# Find top 3 matching jobs
top_jobs = find_top_jobs(resume_text, job_list, top_k=3)
logging.info(f"\nTop Jobs List: {top_jobs}")

