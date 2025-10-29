from transformers import AutoTokenizer, AutoModelForSequenceClassification, PegasusTokenizer, PegasusForConditionalGeneration
import torch
import traceback

# Load FinBERT model and tokenizer
finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
print("FinBERT model loaded successfully.")

# Load Financial PEGASUS model and tokenizer
summarizer_tokenizer = PegasusTokenizer.from_pretrained("human-centered-summarization/financial-summarization-pegasus")
summarizer_model = PegasusForConditionalGeneration.from_pretrained("human-centered-summarization/financial-summarization-pegasus")

# FIX: Resize token embeddings to match tokenizer vocabulary size.
# This corrects the mismatch that causes the IndexError.
summarizer_model.resize_token_embeddings(len(summarizer_tokenizer))

print("Financial PEGASUS model loaded successfully.")

def analyze_sentiment(text: str):
    """
    Analyzes the sentiment of a given text using FinBERT.
    """
    inputs = finbert_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = finbert_model(**inputs)

    scores = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
    labels = {0: 'positive', 1: 'negative', 2: 'neutral'}
    highest_score_index = torch.argmax(scores).item()
    sentiment = labels[highest_score_index]
    confidence = scores[highest_score_index].item()
    return {"sentiment": sentiment, "confidence": confidence}

def summarize_text(text: str):
    """
    Summarizes a given text using the Financial PEGASUS model.
    Includes checks for text length and detailed error logging.
    """
    try:
        # Simple text cleaning to remove excess whitespace
        clean_text = ' '.join(text.split())

        # Check for minimum word count. Summarization can fail on very short texts.
        if len(clean_text.split()) < 30:
            return "Article is too short to generate a meaningful summary."

        inputs = summarizer_tokenizer.encode(clean_text, return_tensors='pt', truncation=True, max_length=1024)
        with torch.no_grad():
            summary_ids = summarizer_model.generate(inputs, max_length=256, num_beams=5, early_stopping=True)
        
        summary = summarizer_tokenizer.decode(summary_ids[0], skip_special_tokens=True)

        # Check if the model returned an empty string.
        if not summary.strip():
            return "The model could not generate a summary for this content."
            
        return summary
    except Exception as e:
        # Enhanced error logging
        print("="*50)
        print(f"ERROR DURING SUMMARIZATION: {e}")
        traceback.print_exc()
        print("="*50)
        return "An internal error occurred while generating the summary. Check server logs for details."

