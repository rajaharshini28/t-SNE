import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

st.title("t-SNE Visualization")

data = {
    "Age":[19,21,20,23,31,22,35,23,64,30],
    "Income":[15,15,16,16,17,17,18,18,19,19],
    "Spending":[39,81,6,77,40,76,6,94,3,72]
}

df = pd.DataFrame(data)

perplexity = st.sidebar.slider(
    "Perplexity",
    2,
    9,
    5
)

X = StandardScaler().fit_transform(df)

tsne = TSNE(
    n_components=2,
    perplexity=perplexity,
    random_state=42
)

X_tsne = tsne.fit_transform(X)

result = pd.DataFrame(
    X_tsne,
    columns=["Dim1","Dim2"]
)

st.dataframe(result)

fig, ax = plt.subplots()

ax.scatter(
    result["Dim1"],
    result["Dim2"]
)

ax.set_xlabel("Dimension 1")
ax.set_ylabel("Dimension 2")

st.pyplot(fig)