
import pandas as pd
import csv
from sklearn.feature_extraction.text import CountVectorizer
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from bertopic.representation import KeyBERTInspired
import openai
from bertopic.representation import OpenAI
from hdbscan import HDBSCAN
from scipy.cluster import hierarchy as sch

csv.field_size_limit(100000000)


def process_docs(corpus):
    # read the csv file and return only the documents
    df = pd.read_csv(corpus, engine='python')
    df1 = df['text']  # [0:582]
    documents = df1.to_list()
    documents = [str(element) for element in documents]
    classes = df["subcorpus"].to_list()
    return documents, classes


def create_topic_model(documents, saved_model):
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    prompt = """
        I have a topic that contains the following documents:
        [DOCUMENTS]
        The topic is described by the following keywords: [KEYWORDS]

        Based on the information above, extract a short topic label in the following format:
        topic: <topic label>
        """
    representation_model = KeyBERTInspired()
    #representation_model = OpenAI(client, model="gpt-4o-mini", prompt=prompt, chat=True)
    hdbscan_model = HDBSCAN(min_cluster_size=25, metric='euclidean', cluster_selection_method='eom',
                            prediction_data=True)
    topic_model = BERTopic(verbose=True, representation_model=representation_model, hdbscan_model=hdbscan_model,
                           embedding_model=embed_model)#, vectorizer_model=vectorizer_model)
    topics, probs = topic_model.fit_transform(documents)
    topic_model.save(saved_model, serialization="safetensors", save_ctfidf=True, save_embedding_model=True)


def filter_classes(orig_documents, orig_classes, ind=False):
    filtered_documents = []
    filtered_classes = []

    for doc, cls in zip(orig_documents, orig_classes):
        if ind:
            if cls == 'individuals':
                filtered_documents.append(doc)
                filtered_classes.append(cls)
        else:
            if cls != 'individuals':
                filtered_documents.append(doc)
                filtered_classes.append(cls)
    return filtered_documents, filtered_classes


# create and save model
docs, classes = process_docs("AI_corpus.csv")
filtered_documents, filtered_classes = filter_classes(docs, classes, ind=True)
#create_topic_model(filtered_documents, "topic_model_ind5")
# do stuff
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
trained_model = BERTopic.load("topic_model_ind5", embedding_model=embed_model)
# Further reduce topics
trained_model.reduce_topics(filtered_documents, nr_topics='auto')


# fine-tune representations
vectorizer_model = CountVectorizer(stop_words="english") #ngram_range=(1, 3)
trained_model.update_topics(filtered_documents, vectorizer_model=vectorizer_model)


# Hierarchical topics
linkage_function = lambda x: sch.linkage(x, 'single', optimal_ordering=True)
hierarchical_topics = trained_model.hierarchical_topics(filtered_documents, linkage_function=linkage_function)
fig_h = trained_model.visualize_hierarchy(hierarchical_topics=hierarchical_topics)
fig_h.write_html("results/hierarchical.html")


### similar_topics, similarity = topic_model.find_topics("motor", top_n=5)
### >>> topic_model.get_topic(similar_topics[0])

#topics_per_class = trained_model.topics_per_class(docs, classes=classes)
topics_per_class = trained_model.topics_per_class(filtered_documents, classes=filtered_classes)
fig_class = trained_model.visualize_topics_per_class(topics_per_class, top_n_topics=10)
fig_class.write_html("results/per_class.html")

# Access updated topics
topics = trained_model.topics_
#print(topics)
print("get topic info")
info = trained_model.get_topic_info().drop("Representative_Docs", axis=1)#.to_string()
print(info.to_string())
#with open('info.csv', 'w') as out:
#    info.to_csv(out, sep='\t')

#print(trained_model.get_topic_freq().head(19))
fig1 = trained_model.visualize_topics()
fig1.write_html("results/topics.html")
fig2 = trained_model.visualize_heatmap()
fig2.write_html("results/heatmap.html")
fig3 = trained_model.visualize_barchart()
fig3.write_html("results/barchart.html")