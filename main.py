#from embedded import EmbeddingPipeline
from consine_similarity import CosineSimilarity

if __name__ == "__main__":
    # emb_pipe = EmbeddingPipeline()
    # emb_pipe.execute(data_length=200)
    query = "Today is a beautiful day with good weather, it would be greate if we could hang out."
    cosine_sim = CosineSimilarity()
    cosine_sim.calculate_top_k_similarity(query, 3)
    cosine_sim.display_cluter(query)