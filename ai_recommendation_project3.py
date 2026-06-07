"""
Project 3: AI Recommendation Logic
Content-Based Recommendation System using TF-IDF + Cosine Similarity

How it works:
1. Takes at least 3 user interests.
2. Converts item descriptions and user preferences into TF-IDF vectors.
3. Calculates cosine similarity between the user profile and every item.
4. Sorts items by similarity score.
5. Displays the Top-N recommendations.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATASET_PATH = "items_dataset.csv"


def load_items(path: str = DATASET_PATH) -> pd.DataFrame:
    """Load the item dataset and combine searchable text fields."""
    df = pd.read_csv(path)

    required_columns = {"title", "category", "difficulty", "tags", "description"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing these columns: {missing}")

    df["combined_text"] = (
        df["title"].fillna("") + " " +
        df["category"].fillna("") + " " +
        df["difficulty"].fillna("") + " " +
        df["tags"].fillna("") + " " +
        df["description"].fillna("")
    )

    return df


def get_user_preferences() -> str:
    """
    Ask the user for interests.
    The task requires enough user input, so we require at least 3 interests.
    """
    while True:
        raw_input_text = input(
            "Enter at least 3 interests separated by commas "
            "(example: python, ai, automation): "
        ).strip()

        interests = [item.strip() for item in raw_input_text.split(",") if item.strip()]

        if len(interests) >= 3:
            return " ".join(interests)

        print("Please enter at least 3 interests to improve recommendation accuracy.\n")


def recommend_items(user_profile: str, df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """
    Build TF-IDF vectors, calculate cosine similarity, and return top recommendations.
    """
    # Put item text and user profile in the same vector space
    documents = df["combined_text"].tolist() + [user_profile]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)

    # Last vector belongs to the user profile
    item_vectors = tfidf_matrix[:-1]
    user_vector = tfidf_matrix[-1]

    similarity_scores = cosine_similarity(user_vector, item_vectors).flatten()

    result = df.copy()
    result["similarity_score"] = similarity_scores

    # Sort descending to put the most relevant items first
    result = result.sort_values(by="similarity_score", ascending=False)

    return result.head(top_n)


def display_recommendations(recommendations: pd.DataFrame) -> None:
    """Print recommendations clearly."""
    print("\nTop Recommendations:")
    print("-" * 60)

    if recommendations["similarity_score"].max() == 0:
        print(
            "No strong match was found. Try using more specific interests "
            "such as: python, ai, web design, data analysis, cloud, security."
        )
        return

    for rank, (_, row) in enumerate(recommendations.iterrows(), start=1):
        percentage = row["similarity_score"] * 100

        print(f"{rank}. {row['title']}")
        print(f"   Category: {row['category']}")
        print(f"   Difficulty: {row['difficulty']}")
        print(f"   Match Score: {percentage:.2f}%")
        print(f"   Why recommended: It matches keywords such as {row['tags']}")
        print("-" * 60)


def main() -> None:
    print("=" * 60)
    print("AI Recommendation Logic - Project 3")
    print("=" * 60)

    df = load_items()
    user_profile = get_user_preferences()

    recommendations = recommend_items(user_profile, df, top_n=5)
    display_recommendations(recommendations)


if __name__ == "__main__":
    main()