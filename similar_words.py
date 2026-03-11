import gensim.downloader as api
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

print("Loading word embeddings...")
model = api.load("glove-wiki-gigaword-50")

print("Type 'quit' to exit.")

def plot_embeddings(center_word, similar_words_list):
    words = [center_word] + [w for w, _ in similar_words_list]
    
    vectors = [model[w] for w in words]

    pca = PCA(n_components=2)
    coords = pca.fit_transform(vectors)

    plt.figure(figsize=(6,6))

    for i, word in enumerate(words):
        x, y = coords[i]
        plt.scatter(x, y)
        plt.text(x+0.01, y+0.01, word)

    plt.title(f"Word Embeddings for '{center_word}'")
    plt.show()


while True:
    word = input("Enter a word: ").strip().lower()

    if word == "quit":
        print("Exiting program...")
        break

    if word not in model:
        print("Word not in vocabulary\n")
        continue

    similar_words = model.most_similar(word, topn=5)

    print("\nSimilar words:")
    for w, score in similar_words:
        print(f"{w} ({score:.2f})")

    print()

    plot_embeddings(word, similar_words)