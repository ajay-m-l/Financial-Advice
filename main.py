from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests
from bs4 import BeautifulSoup
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Import custom modules
from models import analyze_sentiment, summarize_text
from database import init_db, save_analysis, get_sentiment_trends


# ========== IMPACT SCORE FUNCTION ==========
def calculate_impact_score(sentiment_confidence: float, source: str, text: str) -> float:
    """
    Calculates an impact score based on sentiment, source, and keywords.
    """
    sentiment_weight = sentiment_confidence

    source_weights = {"bloomberg": 1.0, "reuters": 0.9, "cnbc": 0.8, "other": 0.6}
    source_key = "other"
    for s in source_weights:
        if s in source.lower():
            source_key = s
            break
    source_weight = source_weights[source_key]

    high_impact_keywords = ["merger", "acquisition", "bankruptcy", "earnings", "profit warning", "fda approval"]
    keyword_score = sum(1 for keyword in high_impact_keywords if keyword in text.lower())
    keyword_weight = min(keyword_score / 5.0, 1.0)

    final_score = (sentiment_weight * 0.5 + source_weight * 0.3 + keyword_weight * 0.2) * 10
    return max(1.0, min(round(final_score, 2), 10.0))


# ========== FASTAPI APP SETUP ==========
app = FastAPI()

# Mount frontend directory
# Ensure you have a 'frontend' directory with your index.html
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/")
def read_root():
    # Make sure the path to index.html is correct
    return FileResponse("frontend/index.html")


# Initialize database on startup
@app.on_event("startup")
def on_startup():
    init_db()


# ========== REQUEST MODEL ==========
class AnalysisRequest(BaseModel):
    source_url: str


# ========== ENDPOINT: ANALYZE NEWS ==========
@app.post("/analyze-news")
def analyze_news_article(request: AnalysisRequest):
    try:
        # Step 1: Fetch article content
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"
            )
        }
        response = requests.get(request.source_url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, "html.parser")
        paragraphs = soup.find_all("p")
        article_text = " ".join([p.get_text() for p in paragraphs])

        if not article_text.strip():
            raise HTTPException(
                status_code=400,
                detail="Could not extract readable text. The site may block scraping or have non-standard HTML."
            )

        # Step 2: Analyze using AI models
        sentiment_result = analyze_sentiment(article_text)
        
        # --- FIX: Added a try-except block for summarization ---
        try:
            summary = summarize_text(article_text)
        except Exception as e:
            print(f"Summarization Error: {e}")
            summary = "Could not generate summary for this article."

        # Step 3: Compute impact score
        impact_score = calculate_impact_score(
            sentiment_confidence=sentiment_result["confidence"],
            source=request.source_url,
            text=article_text,
        )

        # Step 4: Save to database
        save_analysis(
            source=request.source_url,
            sentiment=sentiment_result["sentiment"],
            confidence=sentiment_result["confidence"],
            impact_score=impact_score,
            summary=summary,
        )

        # Step 5: Generate prediction and alert
        prediction_result = get_prediction_and_alert(
            sentiment_result["sentiment"], impact_score
        )

        return {
            "summary": summary,
            "sentiment": sentiment_result["sentiment"],
            "impact_score": impact_score,
            "prediction": prediction_result["prediction"],
            "alert": prediction_result["alert"],
        }

    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch the URL: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")


# ========== ENDPOINT: TRENDS ==========
@app.get("/trends")
def get_trends_data():
    return get_sentiment_trends()


# ========== ALERT LOGIC ==========
def get_prediction_and_alert(sentiment: str, impact_score: float) -> dict:
    prediction = "Hold"
    if sentiment == "positive" and impact_score > 7:
        prediction = "Potential Upward Movement"
    elif sentiment == "negative" and impact_score > 7:
        prediction = "Potential Downward Movement"

    alert = None
    if impact_score > 9.0:
        alert = f"High Impact Alert! Score: {impact_score}"
        print(f"ALERT TRIGGERED: {alert}")

    return {"prediction": prediction, "alert": alert}
