from embedded import EmbeddingPipeline
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

class CosineSimilarity :
    def __init__(self):
        self.pipeline = EmbeddingPipeline()
        self.sentence_list = self.dummy_data()
        self.database = self.pipeline.call_with_retry(lambda: self.pipeline.call_embedding_api(self.sentence_list))

    def dummy_data(self) -> list[str]:
        sport_samples = ["The basketball player scored 40 points in the final game.", 
                    "She trained every morning to prepare for the marathon.",
                    "The football team won the championship after a penalty shootout.",
                    "Swimming is one of the best full-body exercises you can do.",
                    "The tennis match lasted five sets before a winner was declared."
                    ]

        food_samples = ["Pasta with tomato sauce is a classic Italian dish.", 
                        "Fresh herbs like basil and cilantro elevate the flavour of any meal.",
                        "The bakery opened at 6am and sold out of croissants by 8am.",
                        "Sushi requires precise knife skills and very fresh fish.",
                        "A slow-cooked beef stew is perfect for cold winter evenings."
                        ]

        technology_samples = ["Large language models are trained on billions of tokens of text.", 
                        "The new smartphone has a battery that lasts three days on a single charge.",
                        "Kubernetes automatically scales containers based on traffic load.",
                        "Python is the dominant language for AI and data science work.",
                        "Vector databases store embeddings for fast similarity search."
                        ]

        health_samples = [ "Getting eight hours of sleep improves memory and cognitive function.", 
                        "Regular meditation reduces stress and lowers blood pressure.",
                        "Vitamin D deficiency is common in countries with little sunlight.",
                        "Strength training twice a week is recommended for adults over 40.",
                        "Drinking enough water throughout the day boosts energy levels."
                        ]

        sentence_list = sport_samples + food_samples + technology_samples + health_samples

        return sentence_list
    
    def calculate_top_k_similarity(self, query: str, k: int) -> list[str]:
        if self.database is None:
            print("Could not embed sentence list")
            return None
        
        result = self.pipeline.call_with_retry(lambda: self.pipeline.call_embedding_api([query]))

        if result is None:
            print("Could not embed query")
            return None
        
        query_vector = np.array(result[query])

        norm_query = np.linalg.norm(query_vector)

        score = []

        for sentence in self.sentence_list:
            sentence_vector = np.array(self.database[sentence])
            dot_product = np.dot(sentence_vector, query_vector)
            norm_sentence = np.linalg.norm(self.database[sentence])
            cosine_sim = dot_product / (norm_query * norm_sentence)
            score.append(cosine_sim)

        top_k_sim = np.argsort(score)[-k:][::-1]

        result_arr = []
            
        for idx in top_k_sim:
            print(f"{score[idx]:.4f} - {self.sentence_list[idx]}")
            result_arr.append(self.sentence_list[idx])

        return result_arr
    
    def display_cluter(self, query: str):
        query_result = self.pipeline.call_with_retry(lambda: self.pipeline.call_embedding_api([query]))
        query_vector = np.array(query_result[query])
        all_vectors  = np.array([self.database[sentence] for sentence in self.sentence_list] + [query_vector])
        reduced = TSNE(n_components=2, perplexity=5, random_state=42).fit_transform(all_vectors)
        topics = ["Sport"] * 5 + ["Food"] * 5 + ["Technology"] * 5 + ["Health"] * 5
        colours = {"Sport": "red", "Food": "green", "Technology": "blue", "Health": "orange"}

        for i, sentence in enumerate(self.sentence_list):
            x, y = reduced[i]
            topic = topics[i]
            plt.scatter(x, y, color=colours[topic])
            plt.annotate(str(i), (x, y), fontsize=8)

        qx, qy = reduced[len(self.sentence_list)]
        plt.scatter(qx, qy, color='black', marker='*', s=200, zorder=5)
        plt.annotate("Query", (qx, qy), fontsize=8)

        plt.legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=c, label=t)
        for t, c in colours.items()
        ] + [plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='black', markersize=10, label='Query')])
        plt.title("Sentence Embeddings — t-SNE")
        plt.show()