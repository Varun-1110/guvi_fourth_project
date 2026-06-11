import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import nltk
import wordcloud
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------
st.markdown("""
<style>

.main{
    background-color:#0E1117;
}

h1{
    text-align:center;
    color:#00E5FF;
}

h2,h3{
    color:white;
}

[data-testid="stMetricValue"]{
    color:#00E5FF;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# NLTK
# -----------------------------------
nltk.download('stopwords')

# -----------------------------------
# LOAD DATASET
# -----------------------------------
df = pd.read_csv("imdb_movies_2024.csv")

# -----------------------------------
# PREPROCESSING
# -----------------------------------
stop_words = set(stopwords.words('english'))

def preprocess(text):

    if pd.isna(text):
        return ""

    text = text.lower()

    text = re.sub(r'\d+', '', text)

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    text = re.sub(r'\s+', ' ', text)

    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)

df["Cleaned_Storyline"] = (
    df["Storyline"]
    .fillna("")
    .apply(preprocess)
)

# -----------------------------------
# TF-IDF
# -----------------------------------
tfidf = TfidfVectorizer(max_features=5000)

tfidf_matrix = tfidf.fit_transform(
    df["Cleaned_Storyline"]
)

# -----------------------------------
# SIDEBAR
# -----------------------------------
st.sidebar.title("🎬 Navigation")

page = st.sidebar.radio(
    "Choose Page",
    ["Home", "Recommendation", "Dataset"]
)

# -----------------------------------
# HOME PAGE
# -----------------------------------
if page == "Home":

    st.image(
        "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba",
        use_container_width=True
    )

    st.title("🎬 AI Movie Recommendation Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Movies",
        len(df)
    )

    col2.metric(
        "Vocabulary Size",
        len(tfidf.get_feature_names_out())
    )

    col3.metric(
        "Storylines",
        len(df)
    )

    st.markdown("---")

    st.subheader("Project Overview")

    st.write("""
    This Movie Recommendation System uses:

    ✔ NLP Text Cleaning

    ✔ TF-IDF Vectorization

    ✔ Cosine Similarity

    ✔ Storyline Based Recommendations

    ✔ Interactive Dashboard
    """)

    # WordCloud
    st.subheader("Most Frequent Words")

    all_text = " ".join(
        df["Cleaned_Storyline"]
    )

    wordcloud = WordCloud(
        width=1000,
        height=500,
        background_color="black"
    ).generate(all_text)

    fig, ax = plt.subplots(
        figsize=(10,5)
    )

    ax.imshow(wordcloud)

    ax.axis("off")

    st.pyplot(fig)

# -----------------------------------
# RECOMMENDATION PAGE
# -----------------------------------
elif page == "Recommendation":

    st.title("🔍 Movie Recommendation System")

    storyline = st.text_area(
        "Enter Movie Storyline",
        height=200
    )

    if st.button("Recommend Movies"):

        if storyline.strip() == "":
            st.warning(
                "Please enter a storyline."
            )

        else:

            cleaned_story = preprocess(
                storyline
            )

            input_vector = tfidf.transform(
                [cleaned_story]
            )

            similarity = cosine_similarity(
                input_vector,
                tfidf_matrix
            )[0]

            top_idx = (
                similarity.argsort()[-5:][::-1]
            )

            st.success(
                "Top 5 Recommended Movies"
            )

            movies = []
            scores = []

            for rank, idx in enumerate(
                top_idx,
                start=1
            ):

                movies.append(
                    df.iloc[idx]["Movie Name"]
                )

                scores.append(
                    similarity[idx]
                )

                with st.container():

                    col1, col2 = st.columns(
                        [1,3]
                    )

                    with col1:

                        st.image(
                            "https://cdn-icons-png.flaticon.com/512/3418/3418886.png",
                            width=120
                        )

                    with col2:

                        st.subheader(
                            f"{rank}. {df.iloc[idx]['Movie Name']}"
                        )

                        st.progress(
                            float(
                                similarity[idx]
                            )
                        )

                        st.write(
                            f"Similarity Score: {similarity[idx]:.4f}"
                        )

                        with st.expander(
                            "View Storyline"
                        ):
                            st.write(
                                df.iloc[idx]["Storyline"]
                            )

                st.divider()

            # Plotly Chart
            chart_df = pd.DataFrame({

                "Movie": movies,

                "Similarity Score": scores

            })

            fig = px.bar(

                chart_df,

                x="Movie",

                y="Similarity Score",

                title="Top 5 Similar Movies"

            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

# -----------------------------------
# DATASET PAGE
# -----------------------------------
else:

    st.title("📊 Dataset Explorer")

    st.write(
        f"Rows: {df.shape[0]}"
    )

    st.write(
        f"Columns: {df.shape[1]}"
    )

    st.dataframe(
        df,
        use_container_width=True
    )