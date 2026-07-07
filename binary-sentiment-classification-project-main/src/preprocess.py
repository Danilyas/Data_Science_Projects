import re
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from typing import List, Set

# Ensure resources are downloaded (safe to run multiple times)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
    nltk.download('averaged_perceptron_tagger_eng')
    nltk.download('wordnet')

class TextPreprocessor:
    def __init__(self):
        """
        Initialize the preprocessor with lemmatizer and custom stopwords.
        """
        self.lemmatizer = WordNetLemmatizer()
        
        # Define Stopwords (Customized based on EDA)
        base_stops = set(stopwords.words('english'))
        
        # Keep negation words (Critical for sentiment)
        negation_words = {
            'not', 'no', 'nor', 'never', "n't", 'ain', 'aren', "aren't", 
            'couldn', "couldn't", 'didn', "didn't", 'doesn', "doesn't", 
            'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 
            'isn', "isn't", 'mightn', "mightn't", 'mustn', "mustn't", 
            'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 
            'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 
            'wouldn', "wouldn't"
        }
        self.stop_words = base_stops - negation_words
        
        # Add domain stopwords (found in EDA)
        self.stop_words.update({'movie', 'film', 'one', 'cinema', 'watch', 'seen'})

    def _get_wordnet_pos(self, treebank_tag: str) -> str:
        """
        Map NLTK POS tag to WordNet POS tag.
        """
        if treebank_tag.startswith('J'):
            return wordnet.ADJ
        elif treebank_tag.startswith('V'):
            return wordnet.VERB
        elif treebank_tag.startswith('N'):
            return wordnet.NOUN
        elif treebank_tag.startswith('R'):
            return wordnet.ADV
        else:
            return wordnet.NOUN

    def clean_text(self, text: str) -> str:
        """
        Apply basic cleaning: lowercase, HTML removal, punctuation removal.
        """
        if not isinstance(text, str):
            return ""
            
        # 1. Lowercase
        text = text.lower()
        
        # 2. Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # 3. Remove URLs
        text = re.sub(r'http\S+', '', text)
        
        # 4. Remove Punctuation/Numbers (keep only letters and spaces)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # 5. Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    def preprocess(self, text: str) -> str:
        """
        Full pipeline: Clean -> Tokenize -> POS Tag -> Remove Stopwords -> Lemmatize.
        """
        # Step A: Basic Cleaning
        cleaned_text = self.clean_text(text)
        
        # Step B: Tokenization
        words = cleaned_text.split()
        
        if not words:
            return ""

        # Step C: POS Tagging (Batch process for speed)
        pos_tags = nltk.pos_tag(words)
        
        processed_words = []
        for word, tag in pos_tags:
            # Step D: Stopword Removal
            if word not in self.stop_words:
                wn_tag = self._get_wordnet_pos(tag)
                # Step E: Lemmatization
                lemma = self.lemmatizer.lemmatize(word, wn_tag)
                processed_words.append(lemma)
        
        return ' '.join(processed_words)

# Helper function for easy import
def preprocess_text(text: str) -> str:
    preprocessor = TextPreprocessor()
    return preprocessor.preprocess(text)