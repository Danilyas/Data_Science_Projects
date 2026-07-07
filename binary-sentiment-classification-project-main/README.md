# DS part

### Exploratory Data Analysis (EDA)
Dataset contains 50,000 movie reviews. The analysis revealed that the dataset is perfectly balanced, as it contains exactly 25,000 positive and 25,000 negative reviews. It means that  I could use accuracy as primary evaluation metric without needing complex resampling techniques like SMOTE. It was discovered that the raw data was "dirty." The most frequent token across the entire corpus was "br", (<br />). It was clear that an HTML cleaning step would be mandatory in preprocessing pipeline.

I also checked whether the length of a review correlated with its sentiment. I found that positive and negative reviews share an identical length distribution. So, review length is not a predictive feature for this task. An analysis of the most common words showed that generic terms like "movie," "film," and "one" appeared frequently in both positive and negative reviews. This suggested that these domain-specific words were noise rather than signal and should likely be treated as stop-words to improve model focus.


### Feature Engineering and Preprocessing
Based on EDA, I implemented a custom text cleaning function. I utilized a regex-based cleaning approach followed by whitespace splitting. This was chosen over NLTK's word_tokenize for computational efficiency, as punctuation had already been handled during the cleaning phase This function uses regular expressions to strip the HTML tags identified during EDA, remove URLs, and eliminate non-alphabetic characters such as punctuation and numbers. Also I converted all text to lowercase to ensure consistency. For text normalization, I conducted an experiment to compare Stemming (using PorterStemmer) against Lemmatization (using WordNetLemmatizer). While Stemming was slightly faster, it was aggressive and often produced non-words. Lemmatization correctly mapped words to their dictionary roots (e.g., "better" to "good") by utilizing Part-of-Speech tagging. Although Stemming achieved a marginally higher accuracy in initial tests, I decided to proceed with Lemmatization. I prioritized it because it preserves semantic meaning and produces human-readable features, which significantly improves the interpretability of the model for people outside DS field.

Instead of using the standard English stop-word list, I customized it to fit the sentiment analysis context. Negation words like "not," "no," and "never" were removed from the stop-list, as it would invert the meaning of phrases like "not good." Domain-specific noise words found during EDA (such as "movie" and "film") were added to the list to reduce feature space without losing information.

Then I compared two vectorization strategies: Bag-of-Words (CountVectorizer) and TF-IDF. As a baseline I chose Logistic Regression model with both approaches to see which yielded better accuracy. It was showed that Bag-of-Words outperformed TF-IDF on this specific dataset (0.8935 vs. 0.8862). I concluded that for sentiment classification, the raw frequency of intense words is a stronger signal than the penalized weights calculated by TF-IDF. Later I selected Bag-of-Words with Bigrams (1, 2) ( 1, 3 had a little bit lower results) as our final vectorization method to capture important context phrases.


### Model Selection and Training
I compared three standard algorithms for text classification: Logistic Regression, Naive Bayes, and Linear Support Vector Classification. They are the industry standard for high-dimensional, sparse text data. I trained each model using the finalized feature set—lemmatized text vectorized with a Bag-of-Words approach including bigrams—and evaluated them on a held-out validation set. Logistic Regression was a top model. Naive Bayes, while faster to train, lagged behind in accuracy. Thus, I selected Logistic Regression as the final model.


### Overall Performance Evaluation
To verify the model's true capability, I performed a final evaluation on the separate inference.csv dataset. This step served as the ultimate test of generalization.
The model achieved a final test accuracy of 0.90. The classification report confirmed that the model performs equally well on both positive and negative classes, showing high precision and recall scores.


### Potential Business Applications
A streaming service might let this tool sort videos by topic on its own. Because it reads tons of audience comments, the system builds quick tags like "Strong Lead Performance" or "Weak Ending." These snippets show more than scores alone, since they explain what people praise or complain about. Viewers get clearer reasons behind suggestions, shaped purely from feedback patterns. The whole process runs without staff stepping in. Understanding grows deeper when reactions highlight specifics instead of general approval.

Sometimes it helps keep people around longer. When someone grumbles about a show only found here, the site notices that frustration kicking in. That hint lets the service suggest something fresh to watch - maybe toss in a bonus perk too - just as plans start slipping away. A small nudge like that often keeps them from leaving.

Right away, reactions from viewers get tracked once something launches. When people respond to choices - say, who’s cast or shifts in story type - it gives clear clues. These insights shape how projects take form later, both creatively and strategically.



# MLE part

### Repository Overview & Structure
The project is structured to ensure a clear separation between training and inference, allowing for independent scaling and deployment.

* src/preprocess.py: A shared utility containing the TextPreprocessor class. This ensures that the exact same cleaning, tokenization, and lemmatization logic is applied during both training and production.

* src/train/: Contains the training logic and its corresponding Docker environment.

* src/inference/: Contains the prediction logic, evaluation on new data, and its corresponding Docker environment.

* scripts/data_loader.py: A utility to manage raw data ingestion.

* outputs/: A local directory (mounted as a volume in Docker) where serialized models, JSON metrics, and CSV predictions are stored.

### Reproducibility: Step-by-Step Instructions

1. Data preparation
Before running the containers, ensure the raw data is in place:
python scripts/data_loader.py --source data/raw/train.csv --dest data/raw

2. How to Run Training
Build the training image and run the container. The output model and metrics will be saved to your local outputs/ folder.

docker build -t sentiment-train -f src/train/Dockerfile .
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" sentiment-train --input data/raw/train.csv --output-dir outputs

3. How to Run Inference
Run inference using the model generated in the previous step.

docker build -t sentiment-inference -f src/inference/Dockerfile .
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" sentiment-inference --model-path outputs/model.pkl --input data/raw/inference.csv --output-dir outputs


### Description of Outputs
* outputs/model.pkl: The serialized Logistic Regression pipeline (including the CountVectorizer).
* outputs/metrics.json: Validation accuracy and training metadata.
* outputs/predictions.csv: Sentiment predictions for the inference dataset.
* outputs/inference_metrics.json: Performance metrics calculated during the inference stage.

### Final Reported Metrics
Best Validation Accuracy: 0.8960
Best Inference Accuracy: 0.9017