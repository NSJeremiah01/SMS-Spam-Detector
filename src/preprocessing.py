import re 
import nltk

from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import stopwords

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

stop_words = set(stopwords.words("english"))

important_words = {"no", "not", "dont"}

stop_words = stop_words - important_words

def clean_text(text):
  if not isinstance(text, str):
    return ""
  
  text = text.lower()
  text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
  
  return text

def remove_stopwords(text):
  if not isinstance(text, str):
    return ""
  
  words = text.split()
  
  filtered_words = [
    word for word in words
    if word not in stop_words
  ]
  
  return " ".join(filtered_words)

def stem_text(text):
  if not isinstance(text, str):
    return ""
  
  words = text.split()
  
  stemmed_words = [
    stemmer.stem(word)
    for word in words
  ]
  
  return " ".join(stemmed_words)

def lemmatize_text(text):
  if not isinstance(text, str):
    return ""
  
  words = text.split()
  
  lemmatized_words = [
    lemmatizer.lemmatize(word)
    for word in words
  ]
  
  return " ".join(lemmatized_words)